//! Bounded PE header and import inspection adapted from the Runner portable-package verifier.

use std::io::{Read, Seek, SeekFrom};

use object::LittleEndian as LE;
use object::pe::{
    IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DOS_SIGNATURE,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_ARM64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE, IMAGE_NUMBEROF_DIRECTORY_ENTRIES, ImageDataDirectory,
    ImageDelayloadDescriptor, ImageDosHeader, ImageImportDescriptor, ImageNtHeaders64,
    ImageSectionHeader,
};
use object::pod::from_bytes;

use super::Result;

const BAD_PE: &str = "Invalid or unsupported release PE import metadata";
const MAX_SECTIONS: usize = 96;
const MAX_IMPORT_BYTES: usize = 1024 * 1024;
const MAX_DESCRIPTORS: usize = 4096;

struct Image<R> {
    reader: R,
    size: u64,
}

impl<R: Read + Seek> Image<R> {
    fn read(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        let count = u64::try_from(bytes.len()).map_err(|_| BAD_PE)?;
        if offset.checked_add(count).is_none_or(|end| end > self.size) {
            return Err(BAD_PE.into());
        }
        self.reader
            .seek(SeekFrom::Start(offset))
            .map_err(|error| error.to_string())?;
        self.reader
            .read_exact(bytes)
            .map_err(|error| error.to_string())
    }
}

struct Section {
    rva: u64,
    mapped: u64,
    raw_start: u64,
    raw_size: u64,
}

impl Section {
    fn overlaps(&self, other: &Self) -> bool {
        let overlap = |start, size, other_start, other_size| {
            size > 0
                && other_size > 0
                && start < other_start + other_size
                && other_start < start + size
        };
        overlap(self.rva, self.mapped, other.rva, other.mapped)
            || overlap(
                self.raw_start,
                self.raw_size,
                other.raw_start,
                other.raw_size,
            )
    }
}

struct Layout {
    base: u64,
    headers: u64,
    directories: [(u32, u32); IMAGE_NUMBEROF_DIRECTORY_ENTRIES],
    sections: Vec<Section>,
}

impl Layout {
    fn read(
        image: &mut Image<impl Read + Seek>,
        pe_offset: u64,
        nt: &ImageNtHeaders64,
    ) -> Result<Self> {
        let section_count = usize::from(nt.file_header.number_of_sections.get(LE));
        let optional_size = usize::from(nt.file_header.size_of_optional_header.get(LE));
        let optional_min = size_of_val(&nt.optional_header);
        if section_count > MAX_SECTIONS || !(optional_min..=4096).contains(&optional_size) {
            return Err(BAD_PE.into());
        }
        if nt.optional_header.magic.get(LE) != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err(BAD_PE.into());
        }
        let base = nt.optional_header.image_base.get(LE);
        let headers = u64::from(nt.optional_header.size_of_headers.get(LE));
        let directory_count = usize::try_from(nt.optional_header.number_of_rva_and_sizes.get(LE))
            .map_err(|_| BAD_PE)?;
        let mut directories = [(0_u32, 0_u32); IMAGE_NUMBEROF_DIRECTORY_ENTRIES];
        let dir_size = size_of::<ImageDataDirectory>();
        if directory_count > directories.len()
            || directory_count > (optional_size - optional_min) / dir_size
        {
            return Err(BAD_PE.into());
        }
        let dir_offset = pe_offset
            .checked_add(u64::try_from(size_of::<ImageNtHeaders64>()).map_err(|_| BAD_PE)?)
            .ok_or(BAD_PE)?;
        let dir_bytes = directory_count * dir_size;
        let mut dir_data =
            [0_u8; IMAGE_NUMBEROF_DIRECTORY_ENTRIES * size_of::<ImageDataDirectory>()];
        image.read(dir_offset, &mut dir_data[..dir_bytes])?;
        let mut dir_tail = &dir_data[..dir_bytes];
        for directory in &mut directories[..directory_count] {
            let (entry, tail) = from_bytes::<ImageDataDirectory>(dir_tail).map_err(|()| BAD_PE)?;
            *directory = (entry.virtual_address.get(LE), entry.size.get(LE));
            dir_tail = tail;
        }

        let nt_prefix = size_of::<ImageNtHeaders64>() - optional_min;
        let section_table =
            pe_offset + u64::try_from(nt_prefix + optional_size).map_err(|_| BAD_PE)?;
        let section_size = size_of::<ImageSectionHeader>();
        let section_bytes = section_count * section_size;
        let section_end = section_table + u64::try_from(section_bytes).map_err(|_| BAD_PE)?;
        if !(section_end..=image.size).contains(&headers) {
            return Err(BAD_PE.into());
        }
        let mut section_data = [0_u8; MAX_SECTIONS * size_of::<ImageSectionHeader>()];
        image.read(section_table, &mut section_data[..section_bytes])?;
        let mut sections = Vec::with_capacity(section_count);
        let mut section_tail = &section_data[..section_bytes];
        for _ in 0..section_count {
            let (header, tail) =
                from_bytes::<ImageSectionHeader>(section_tail).map_err(|()| BAD_PE)?;
            section_tail = tail;
            let raw_size = u64::from(header.size_of_raw_data.get(LE));
            let section = Section {
                rva: u64::from(header.virtual_address.get(LE)),
                mapped: u64::from(header.virtual_size.get(LE)).max(raw_size),
                raw_start: u64::from(header.pointer_to_raw_data.get(LE)),
                raw_size,
            };
            if section.raw_start + section.raw_size > image.size
                || section.rva + section.mapped > u64::from(u32::MAX)
                || (section.mapped > 0 && section.rva < headers)
                || sections.iter().any(|other| section.overlaps(other))
            {
                return Err(BAD_PE.into());
            }
            sections.push(section);
        }
        Ok(Self {
            base,
            headers,
            directories,
            sections,
        })
    }

    fn location(&self, rva: u64, count: u64) -> Result<(u64, u64)> {
        if rva < self.headers {
            let available = self.headers - rva;
            return (count <= available)
                .then_some((rva, available))
                .ok_or_else(|| BAD_PE.into());
        }
        for section in &self.sections {
            if (section.rva..section.rva + section.mapped).contains(&rva) {
                let delta = rva - section.rva;
                return section
                    .raw_size
                    .checked_sub(delta)
                    .filter(|available| count <= *available)
                    .map(|available| (section.raw_start + delta, available))
                    .ok_or_else(|| BAD_PE.into());
            }
        }
        Err(BAD_PE.into())
    }

    fn import_name(&self, image: &mut Image<impl Read + Seek>, rva: u64) -> Result<()> {
        if rva == 0 {
            return Err(BAD_PE.into());
        }
        let (offset, available) = self.location(rva, 1)?;
        let mut bytes = [0; 256];
        let count = usize::try_from(available.min(256)).map_err(|_| BAD_PE)?;
        image.read(offset, &mut bytes[..count])?;
        let end = bytes[..count]
            .iter()
            .position(|&byte| byte == 0)
            .filter(|&end| end > 0)
            .ok_or(BAD_PE)?;
        if !bytes[..end]
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(byte))
        {
            return Err(BAD_PE.into());
        }
        let name = std::str::from_utf8(&bytes[..end])
            .map_err(|_| BAD_PE)?
            .to_ascii_lowercase();
        let external = ["vcruntime", "msvcp", "concrt", "vcomp", "ucrtbased"];
        if external.into_iter().any(|prefix| name.starts_with(prefix))
            || (name.starts_with("msvcr") && name != "msvcrt.dll")
        {
            return Err(format!(
                "Release executable imports external VC runtime {name}"
            ));
        }
        Ok(())
    }

    fn imports(&self, image: &mut Image<impl Read + Seek>, delay: bool) -> Result<()> {
        let (rva, size) = self.directories[if delay {
            IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT
        } else {
            IMAGE_DIRECTORY_ENTRY_IMPORT
        }];
        if rva == 0 && size == 0 {
            return Ok(());
        }
        let width = if delay {
            size_of::<ImageDelayloadDescriptor>()
        } else {
            size_of::<ImageImportDescriptor>()
        };
        let size = usize::try_from(size).map_err(|_| BAD_PE)?;
        if rva == 0 || !(width..=MAX_IMPORT_BYTES).contains(&size) {
            return Err(BAD_PE.into());
        }
        let (offset, _) =
            self.location(u64::from(rva), u64::try_from(size).map_err(|_| BAD_PE)?)?;
        let mut descriptor = [0_u8; size_of::<ImageDelayloadDescriptor>()];
        for index in 0..(size / width).min(MAX_DESCRIPTORS) {
            image.read(
                offset + u64::try_from(index * width).map_err(|_| BAD_PE)?,
                &mut descriptor[..width],
            )?;
            let name = if delay {
                let (entry, _) = from_bytes::<ImageDelayloadDescriptor>(&descriptor[..width])
                    .map_err(|()| BAD_PE)?;
                if entry.is_null() {
                    return Ok(());
                }
                let attributes = entry.attributes.get(LE);
                if attributes & !1 != 0 {
                    return Err(BAD_PE.into());
                }
                let name = u64::from(entry.dll_name_rva.get(LE));
                if attributes == 0 {
                    name.checked_sub(self.base).ok_or(BAD_PE)?
                } else {
                    name
                }
            } else {
                let (entry, _) = from_bytes::<ImageImportDescriptor>(&descriptor[..width])
                    .map_err(|()| BAD_PE)?;
                if entry.is_null() {
                    return Ok(());
                }
                u64::from(entry.name.get(LE))
            };
            self.import_name(image, name)?;
        }
        Err(BAD_PE.into())
    }
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "The binary crate shares PE verification only with its parent."
)]
pub(super) fn verify(
    reader: &mut (impl Read + Seek),
    machine: u16,
    check_imports: bool,
) -> Result<()> {
    if machine != IMAGE_FILE_MACHINE_ARM64.0 && machine != IMAGE_FILE_MACHINE_AMD64.0 {
        return Err("Executable target differs from bundle target.".into());
    }
    let size = reader
        .seek(SeekFrom::End(0))
        .map_err(|error| error.to_string())?;
    let mut image = Image { reader, size };
    let mut dos_bytes = [0_u8; size_of::<ImageDosHeader>()];
    image.read(0, &mut dos_bytes)?;
    let (dos, _) = from_bytes::<ImageDosHeader>(&dos_bytes).map_err(|()| BAD_PE)?;
    let pe_offset = u64::from(dos.e_lfanew.get(LE));
    if dos.e_magic.get(LE) != IMAGE_DOS_SIGNATURE || pe_offset < 64 {
        return Err(BAD_PE.into());
    }
    let mut nt_bytes = [0_u8; size_of::<ImageNtHeaders64>()];
    image.read(pe_offset, &mut nt_bytes)?;
    let (nt, _) = from_bytes::<ImageNtHeaders64>(&nt_bytes).map_err(|()| BAD_PE)?;
    if nt.signature.get(LE) != IMAGE_NT_SIGNATURE || nt.file_header.machine.get(LE).0 != machine {
        return Err("Executable target differs from bundle target.".into());
    }
    if check_imports {
        let layout = Layout::read(&mut image, pe_offset, nt)?;
        layout.imports(&mut image, false)?;
        layout.imports(&mut image, true)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn put16(data: &mut [u8], offset: usize, value: u16) {
        data[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put32(data: &mut [u8], offset: usize, value: u32) {
        data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn image(import: Option<(&str, bool, bool)>) -> Vec<u8> {
        let mut data = vec![0; 1024];
        data[..2].copy_from_slice(b"MZ");
        put32(&mut data, 60, 64);
        data[64..68].copy_from_slice(b"PE\0\0");
        put16(&mut data, 68, IMAGE_FILE_MACHINE_ARM64.0);
        put16(&mut data, 70, 1);
        put16(&mut data, 84, 240);
        put16(&mut data, 88, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        data[112..120].copy_from_slice(&0x0040_0000_u64.to_le_bytes());
        put32(&mut data, 148, 512);
        put32(&mut data, 196, 16);
        for (index, value) in [512, 0x1000, 512, 512].into_iter().enumerate() {
            put32(&mut data, 336 + index * 4, value);
        }
        if let Some((name, delay, address)) = import {
            let directory = if delay {
                IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT
            } else {
                IMAGE_DIRECTORY_ENTRY_IMPORT
            };
            put32(&mut data, 200 + directory * 8, 0x1000);
            put32(&mut data, 204 + directory * 8, if delay { 64 } else { 40 });
            if delay {
                put32(&mut data, 512, u32::from(!address));
                put32(&mut data, 516, if address { 0x0040_1080 } else { 0x1080 });
            } else {
                put32(&mut data, 524, 0x1080);
            }
            data[640..640 + name.len()].copy_from_slice(name.as_bytes());
        }
        data
    }

    fn check(data: &[u8]) -> Result<()> {
        verify(&mut Cursor::new(data), IMAGE_FILE_MACHINE_ARM64.0, true)
    }

    #[test]
    fn system_imports_and_absent_tables_pass() -> Result<()> {
        check(&image(None))?;
        for name in [
            "KERNEL32.dll",
            "ucrtbase.dll",
            "msvcrt.dll",
            "api-ms-win-crt-runtime-l1-1-0.dll",
        ] {
            for delay in [false, true] {
                check(&image(Some((name, delay, false))))?;
            }
        }
        Ok(())
    }

    #[test]
    fn external_runtime_imports_fail_in_both_tables() {
        for name in [
            "VCRUNTIME140.dll",
            "msvcp140.dll",
            "concrt140.dll",
            "vcomp140.dll",
            "msvcr120.dll",
            "ucrtbased.dll",
        ] {
            for delay in [false, true] {
                assert!(
                    check(&image(Some((name, delay, false))))
                        .is_err_and(|error| error.contains("external VC runtime"))
                );
            }
        }
    }

    #[test]
    fn delay_virtual_addresses_pass_and_invalid_attributes_fail() -> Result<()> {
        check(&image(Some(("KERNEL32.dll", true, true))))?;
        for (attribute, name) in [(2, 0x1080), (0, 1)] {
            let mut data = image(Some(("KERNEL32.dll", true, false)));
            put32(&mut data, 512, attribute);
            put32(&mut data, 516, name);
            assert!(check(&data).is_err());
        }
        Ok(())
    }

    #[test]
    fn wrong_machine_truncated_and_unmapped_tables_fail() -> Result<()> {
        let mut data = image(Some(("kernel32.dll", false, false)));
        assert!(check(&data[..100]).is_err());
        assert!(verify(&mut Cursor::new(&data), IMAGE_FILE_MACHINE_AMD64.0, false).is_err());
        verify(&mut Cursor::new(&data), IMAGE_FILE_MACHINE_ARM64.0, false)?;
        let mut amd64 = image(Some(("kernel32.dll", false, false)));
        put16(&mut amd64, 68, IMAGE_FILE_MACHINE_AMD64.0);
        verify(&mut Cursor::new(&amd64), IMAGE_FILE_MACHINE_AMD64.0, true)?;
        put32(&mut data, 208, 0x1300);
        assert!(check(&data).is_err());
        put32(&mut data, 208, 0x1000);
        put32(&mut data, 212, 20);
        assert!(check(&data).is_err());
        Ok(())
    }

    #[test]
    fn malformed_module_names_and_overlapping_sections_fail() {
        for name in ["", "bad/name.dll", &"a".repeat(256)] {
            assert!(check(&image(Some((name, false, false)))).is_err());
        }
        let mut data = image(None);
        put16(&mut data, 70, 2);
        data.copy_within(328..368, 368);
        assert!(check(&data).is_err());
    }
}
