//! Pure-Rust SPIR-V 1.6 compute shader emitter for Qualcomm Adreno Vulkan kernels.
//!
//! Emits validated SPIR-V 1.6 binary modules without external shader compilers (`glslang`,
//! `naga`, or `shaderc`), covering both `#39` (`PQ2_0`/`PTQ1_0` integer matrix-vector
//! projections with optional core SPIR-V 1.6 `OpSDot` integer dot product) and `#40` (fused
//! and 3-stage decomposed attention with explicit IEEE-754 binary16 probability rounding).
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use bonsai_native_hash::Hasher;

use crate::{Error, ProjectionKernelPath};

// Explicit SPIR-V 1.6 version word (matches spirv::MAJOR_VERSION = 1, spirv::MINOR_VERSION = 6).
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
const WORKGROUP_X: u32 = 64;
const RMS_NORM_VEC4_WG_X: u32 = 256;
const MAX_RMS_NORM_VEC4_CHUNKS: usize = 8;

/// Maximum hidden dimension cached in local `vec4` registers by [`rms_norm_vec4_f32_with_subgroup`]
/// and [`add_rms_norm_vec4_f32_with_subgroup`] (`256` threads * `4` lanes * `8` chunks = `8192`).
pub const MAX_RMS_NORM_VEC4_DIM: usize = 8192;

trait SpirvWord {
    fn word(self) -> u32;
}

macro_rules! impl_spirv_word {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SpirvWord for $ty {
                #[expect(
                    clippy::as_conversions,
                    reason = "spirv repr(u32) enum does not implement Into<u32>"
                )]
                fn word(self) -> u32 {
                    self as u32
                }
            }
        )+
    };
}

impl_spirv_word!(
    spirv::AddressingModel,
    spirv::BuiltIn,
    spirv::Capability,
    spirv::CooperativeMatrixLayout,
    spirv::CooperativeMatrixUse,
    spirv::Decoration,
    spirv::ExecutionMode,
    spirv::ExecutionModel,
    spirv::GlslStd450Op,
    spirv::MemoryModel,
    spirv::PackedVectorFormat,
    spirv::Scope,
    spirv::StorageClass,
);

#[derive(Clone, Copy)]
enum ElemType {
    U32,
    F16,
    F32,
    Uvec4,
    Vec4,
}

#[derive(Clone, Copy)]
enum AccessMode {
    ReadOnly,
    ReadWrite,
}

struct ShaderBuilder {
    next_id: u32,
    use_subgroup_shuffle: bool,
    memory_model_kind: spirv::MemoryModel,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    ext_inst_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    annotations: Vec<u32>,
    types_consts_globals: Vec<u32>,
    fn_header: Vec<u32>,
    fn_body: Vec<u32>,

    glsl_id: u32,
    void_t: u32,
    bool_t: u32,
    u32_t: u32,
    i32_t: u32,
    f16_t: Option<u32>,
    f32_t: u32,
    vec2f32_t: u32,
    vec3u32_t: u32,
    uvec4_t: u32,
    vec4f32_t: u32,

    ptr_input_vec3u32_t: u32,
    ptr_input_u32_t: u32,
    ptr_fn_f32_t: Option<u32>,
    ptr_fn_u32_t: Option<u32>,
    ptr_fn_i32_t: Option<u32>,
    ptr_fn_uvec4_t: Option<u32>,
    ptr_fn_vec4f32_t: Option<u32>,
    ptr_push_u32_t: Option<u32>,
    ptr_sb_u32_t: Option<u32>,
    ptr_sb_f16_t: Option<u32>,
    ptr_sb_f32_t: Option<u32>,
    ptr_sb_uvec4_t: Option<u32>,
    ptr_sb_vec4f32_t: Option<u32>,
    ptr_wg_f16_t: Option<u32>,
    ptr_wg_f32_t: Option<u32>,
    ptr_wg_u32_t: Option<u32>,
    ptr_wg_uvec4_t: Option<u32>,
    ptr_wg_vec4f32_t: Option<u32>,

    rt_u32_t: Option<u32>,
    rt_f16_t: Option<u32>,
    rt_f32_t: Option<u32>,
    rt_uvec4_t: Option<u32>,
    rt_vec4f32_t: Option<u32>,
    ro_u32_buf_t: Option<u32>,
    rw_u32_buf_t: Option<u32>,
    ro_f16_buf_t: Option<u32>,
    rw_f16_buf_t: Option<u32>,
    ro_f32_buf_t: Option<u32>,
    rw_f32_buf_t: Option<u32>,
    ro_uvec4_buf_t: Option<u32>,
    rw_uvec4_buf_t: Option<u32>,
    ro_vec4f32_buf_t: Option<u32>,
    rw_vec4f32_buf_t: Option<u32>,

    u32_consts: BTreeMap<u32, u32>,
    i32_consts: BTreeMap<u32, u32>,
    f32_consts: BTreeMap<u32, u32>,
    sdot_tmp_vars: Option<(u32, u32)>,

    main_fn_id: u32,
    current_label: u32,
    entry_interface: Vec<u32>,
    gid_var: Option<u32>,
    lid_var: Option<u32>,
    wid_var: Option<u32>,
}

fn try_push_inst(out: &mut Vec<u32>, op: spirv::Op, operands: &[u32]) -> Result<(), Error> {
    let opcode = u16::try_from(u32::from(op))
        .map_err(|_| Error::InvalidInput(format!("SPIR-V opcode {op:?} exceeds u16 range")))?;
    let word_count = operands
        .len()
        .checked_add(1)
        .and_then(|count| u16::try_from(count).ok())
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "SPIR-V instruction {op:?} word count exceeds u16::MAX ({} operands)",
                operands.len()
            ))
        })?;
    out.push((u32::from(word_count) << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
    Ok(())
}

fn push_inst(out: &mut Vec<u32>, op: spirv::Op, operands: &[u32]) {
    if try_push_inst(out, op, operands).is_err() {
        // Fail closed: emit a zero-word-count sentinel without operands so
        // `validate_spirv_module` rejects the module instead of silently
        // truncating a >16-bit word count or decoding operands as instructions.
        out.push(0);
    }
}

fn encode_string(text: &str) -> Vec<u32> {
    let bytes = text.as_bytes();
    let total = bytes.len() + 1;
    let word_count = total.div_ceil(4);
    let mut words = vec![0_u32; word_count];
    for (index, &byte) in bytes.iter().enumerate() {
        let shift = (index % 4) * 8;
        words[index / 4] |= u32::from(byte) << shift;
    }
    words
}

impl ShaderBuilder {
    fn new(use_sdot: bool, push_u32_count: usize) -> (Self, Option<u32>) {
        Self::new_with_subgroup(use_sdot, false, push_u32_count)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Initializes all SPIR-V type/pointer/constant caches and entry block."
    )]
    fn new_with_subgroup(
        use_sdot: bool,
        use_subgroup_shuffle: bool,
        push_u32_count: usize,
    ) -> (Self, Option<u32>) {
        let mut this = Self {
            next_id: 1,
            use_subgroup_shuffle,
            memory_model_kind: spirv::MemoryModel::GLSL450,
            capabilities: Vec::new(),
            extensions: Vec::new(),
            ext_inst_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            annotations: Vec::new(),
            types_consts_globals: Vec::new(),
            fn_header: Vec::new(),
            fn_body: Vec::new(),
            glsl_id: 0,
            void_t: 0,
            bool_t: 0,
            u32_t: 0,
            i32_t: 0,
            f16_t: None,
            f32_t: 0,
            vec2f32_t: 0,
            vec3u32_t: 0,
            uvec4_t: 0,
            vec4f32_t: 0,
            ptr_input_vec3u32_t: 0,
            ptr_input_u32_t: 0,
            ptr_fn_f32_t: None,
            ptr_fn_u32_t: None,
            ptr_fn_i32_t: None,
            ptr_fn_uvec4_t: None,
            ptr_fn_vec4f32_t: None,
            ptr_push_u32_t: None,
            ptr_sb_u32_t: None,
            ptr_sb_f16_t: None,
            ptr_sb_f32_t: None,
            ptr_sb_uvec4_t: None,
            ptr_sb_vec4f32_t: None,
            ptr_wg_f16_t: None,
            ptr_wg_f32_t: None,
            ptr_wg_u32_t: None,
            ptr_wg_uvec4_t: None,
            ptr_wg_vec4f32_t: None,
            rt_u32_t: None,
            rt_f16_t: None,
            rt_f32_t: None,
            rt_uvec4_t: None,
            rt_vec4f32_t: None,
            ro_u32_buf_t: None,
            rw_u32_buf_t: None,
            ro_f16_buf_t: None,
            rw_f16_buf_t: None,
            ro_f32_buf_t: None,
            rw_f32_buf_t: None,
            ro_uvec4_buf_t: None,
            rw_uvec4_buf_t: None,
            ro_vec4f32_buf_t: None,
            rw_vec4f32_buf_t: None,
            u32_consts: BTreeMap::new(),
            i32_consts: BTreeMap::new(),
            f32_consts: BTreeMap::new(),
            sdot_tmp_vars: None,
            main_fn_id: 0,
            current_label: 0,
            entry_interface: Vec::new(),
            gid_var: None,
            lid_var: None,
            wid_var: None,
        };

        push_inst(
            &mut this.capabilities,
            spirv::Op::Capability,
            &[spirv::Capability::Shader.word()],
        );
        if use_subgroup_shuffle {
            push_inst(
                &mut this.capabilities,
                spirv::Op::Capability,
                &[spirv::Capability::GroupNonUniform.word()],
            );
            push_inst(
                &mut this.capabilities,
                spirv::Op::Capability,
                &[spirv::Capability::GroupNonUniformShuffle.word()],
            );
        }
        if use_sdot {
            push_inst(
                &mut this.capabilities,
                spirv::Op::Capability,
                &[spirv::Capability::DotProduct.word()],
            );
            push_inst(
                &mut this.capabilities,
                spirv::Op::Capability,
                &[spirv::Capability::DotProductInput4x8BitPacked.word()],
            );
        }

        let glsl_id = this.alloc_id();
        this.glsl_id = glsl_id;
        let mut ext_import = vec![glsl_id];
        ext_import.extend(encode_string("GLSL.std.450"));
        push_inst(
            &mut this.ext_inst_imports,
            spirv::Op::ExtInstImport,
            &ext_import,
        );
        push_inst(
            &mut this.memory_model,
            spirv::Op::MemoryModel,
            &[
                spirv::AddressingModel::Logical.word(),
                spirv::MemoryModel::GLSL450.word(),
            ],
        );

        this.init_core_types();
        let push_var = this.init_push_constants(push_u32_count);

        let fn_t = this.alloc_id();
        push_inst(
            &mut this.types_consts_globals,
            spirv::Op::TypeFunction,
            &[fn_t, this.void_t],
        );

        let main_id = this.alloc_id();
        this.main_fn_id = main_id;
        let entry_lbl = this.alloc_id();
        this.current_label = entry_lbl;
        push_inst(
            &mut this.fn_header,
            spirv::Op::Function,
            &[
                this.void_t,
                main_id,
                spirv::FunctionControl::NONE.bits(),
                fn_t,
            ],
        );
        push_inst(&mut this.fn_header, spirv::Op::Label, &[entry_lbl]);

        (this, push_var)
    }

    fn init_core_types(&mut self) {
        self.void_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeVoid,
            &[self.void_t],
        );
        self.bool_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeBool,
            &[self.bool_t],
        );
        self.u32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeInt,
            &[self.u32_t, 32, 0],
        );
        self.i32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeInt,
            &[self.i32_t, 32, 1],
        );
        self.f32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeFloat,
            &[self.f32_t, 32],
        );
        self.vec2f32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeVector,
            &[self.vec2f32_t, self.f32_t, 2],
        );
        self.vec3u32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeVector,
            &[self.vec3u32_t, self.u32_t, 3],
        );
        self.uvec4_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeVector,
            &[self.uvec4_t, self.u32_t, 4],
        );
        self.vec4f32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeVector,
            &[self.vec4f32_t, self.f32_t, 4],
        );
        self.ptr_input_vec3u32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[
                self.ptr_input_vec3u32_t,
                spirv::StorageClass::Input.word(),
                self.vec3u32_t,
            ],
        );
        self.ptr_input_u32_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[
                self.ptr_input_u32_t,
                spirv::StorageClass::Input.word(),
                self.u32_t,
            ],
        );
    }

    fn init_push_constants(&mut self, push_u32_count: usize) -> Option<u32> {
        if push_u32_count == 0 {
            return None;
        }
        let struct_t = self.alloc_id();
        let mut operands = vec![struct_t];
        for _ in 0..push_u32_count {
            operands.push(self.u32_t);
        }
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeStruct,
            &operands,
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[struct_t, spirv::Decoration::Block.word()],
        );
        for idx in 0..push_u32_count {
            let idx_u32 = u32::try_from(idx).unwrap_or(0);
            push_inst(
                &mut self.annotations,
                spirv::Op::MemberDecorate,
                &[
                    struct_t,
                    idx_u32,
                    spirv::Decoration::Offset.word(),
                    idx_u32 * 4,
                ],
            );
        }
        let ptr_push_struct = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[
                ptr_push_struct,
                spirv::StorageClass::PushConstant.word(),
                struct_t,
            ],
        );
        let ptr_push_u32 = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[
                ptr_push_u32,
                spirv::StorageClass::PushConstant.word(),
                self.u32_t,
            ],
        );
        self.ptr_push_u32_t = Some(ptr_push_u32);
        let var_id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[
                ptr_push_struct,
                var_id,
                spirv::StorageClass::PushConstant.word(),
            ],
        );
        self.record_entry_interface(var_id);
        Some(var_id)
    }

    fn record_entry_interface(&mut self, var_id: u32) {
        if !self.entry_interface.contains(&var_id) {
            self.entry_interface.push(var_id);
        }
    }

    const fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn finish(self) -> Vec<u32> {
        self.finish_with_local_size([WORKGROUP_X, 1, 1])
    }

    fn finish_with_local_size(mut self, local_size: [u32; 3]) -> Vec<u32> {
        let mut ep = vec![spirv::ExecutionModel::GLCompute.word(), self.main_fn_id];
        ep.extend(encode_string("main"));
        ep.extend(self.entry_interface.iter().copied());
        push_inst(&mut self.entry_points, spirv::Op::EntryPoint, &ep);
        push_inst(
            &mut self.execution_modes,
            spirv::Op::ExecutionMode,
            &[
                self.main_fn_id,
                spirv::ExecutionMode::LocalSize.word(),
                local_size[0],
                local_size[1],
                local_size[2],
            ],
        );
        push_inst(&mut self.fn_body, spirv::Op::Return, &[]);
        push_inst(&mut self.fn_body, spirv::Op::FunctionEnd, &[]);

        let mut words = Vec::with_capacity(
            5 + self.capabilities.len()
                + self.extensions.len()
                + self.ext_inst_imports.len()
                + self.memory_model.len()
                + self.entry_points.len()
                + self.execution_modes.len()
                + self.annotations.len()
                + self.types_consts_globals.len()
                + self.fn_header.len()
                + self.fn_body.len(),
        );
        words.push(spirv::MAGIC_NUMBER);
        words.push(SPIRV_VERSION_1_6);
        words.push(0);
        words.push(self.next_id);
        words.push(0);
        words.extend(self.capabilities);
        words.extend(self.extensions);
        words.extend(self.ext_inst_imports);
        words.extend(self.memory_model);
        words.extend(self.entry_points);
        words.extend(self.execution_modes);
        words.extend(self.annotations);
        words.extend(self.types_consts_globals);
        words.extend(self.fn_header);
        words.extend(self.fn_body);
        words
    }

    fn cached_const(
        map: &mut BTreeMap<u32, u32>,
        next_id: &mut u32,
        types_consts_globals: &mut Vec<u32>,
        ty: u32,
        bits: u32,
    ) -> u32 {
        *map.entry(bits).or_insert_with(|| {
            let id = *next_id;
            *next_id += 1;
            push_inst(types_consts_globals, spirv::Op::Constant, &[ty, id, bits]);
            id
        })
    }

    fn const_u32(&mut self, value: u32) -> u32 {
        Self::cached_const(
            &mut self.u32_consts,
            &mut self.next_id,
            &mut self.types_consts_globals,
            self.u32_t,
            value,
        )
    }

    fn const_i32(&mut self, value: i32) -> u32 {
        Self::cached_const(
            &mut self.i32_consts,
            &mut self.next_id,
            &mut self.types_consts_globals,
            self.i32_t,
            value.cast_unsigned(),
        )
    }

    fn const_f32(&mut self, value: f32) -> u32 {
        Self::cached_const(
            &mut self.f32_consts,
            &mut self.next_id,
            &mut self.types_consts_globals,
            self.f32_t,
            value.to_bits(),
        )
    }

    fn const_f16_zero(&mut self) -> u32 {
        let f16_t = self.f16_type();
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Constant,
            &[f16_t, id, 0],
        );
        id
    }

    fn global_invocation_id(&mut self) -> u32 {
        if let Some(id) = self.gid_var {
            return id;
        }
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[
                self.ptr_input_vec3u32_t,
                var,
                spirv::StorageClass::Input.word(),
            ],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[
                var,
                spirv::Decoration::BuiltIn.word(),
                spirv::BuiltIn::GlobalInvocationId.word(),
            ],
        );
        self.record_entry_interface(var);
        self.gid_var = Some(var);
        var
    }

    fn local_invocation_id(&mut self) -> u32 {
        if let Some(id) = self.lid_var {
            return id;
        }
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[
                self.ptr_input_vec3u32_t,
                var,
                spirv::StorageClass::Input.word(),
            ],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[
                var,
                spirv::Decoration::BuiltIn.word(),
                spirv::BuiltIn::LocalInvocationId.word(),
            ],
        );
        self.record_entry_interface(var);
        self.lid_var = Some(var);
        var
    }

    fn workgroup_id(&mut self) -> u32 {
        if let Some(id) = self.wid_var {
            return id;
        }
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[
                self.ptr_input_vec3u32_t,
                var,
                spirv::StorageClass::Input.word(),
            ],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[
                var,
                spirv::Decoration::BuiltIn.word(),
                spirv::BuiltIn::WorkgroupId.word(),
            ],
        );
        self.record_entry_interface(var);
        self.wid_var = Some(var);
        var
    }

    fn load_input_component(&mut self, builtin_var: u32, comp: u32) -> u32 {
        let comp_const = self.const_u32(comp);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[self.ptr_input_u32_t, ptr, builtin_var, comp_const],
        );
        let val = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Load, &[self.u32_t, val, ptr]);
        val
    }

    fn runtime_array_type(&mut self, elem: ElemType) -> u32 {
        match elem {
            ElemType::U32 => {
                if let Some(id) = self.rt_u32_t {
                    return id;
                }
                let rt = self.alloc_id();
                push_inst(
                    &mut self.types_consts_globals,
                    spirv::Op::TypeRuntimeArray,
                    &[rt, self.u32_t],
                );
                push_inst(
                    &mut self.annotations,
                    spirv::Op::Decorate,
                    &[rt, spirv::Decoration::ArrayStride.word(), 4],
                );
                self.rt_u32_t = Some(rt);
                rt
            }
            ElemType::F16 => {
                if let Some(id) = self.rt_f16_t {
                    return id;
                }
                let f16_t = self.f16_type();
                let rt = self.alloc_id();
                push_inst(
                    &mut self.types_consts_globals,
                    spirv::Op::TypeRuntimeArray,
                    &[rt, f16_t],
                );
                push_inst(
                    &mut self.annotations,
                    spirv::Op::Decorate,
                    &[rt, spirv::Decoration::ArrayStride.word(), 2],
                );
                self.rt_f16_t = Some(rt);
                rt
            }
            ElemType::F32 => {
                if let Some(id) = self.rt_f32_t {
                    return id;
                }
                let rt = self.alloc_id();
                push_inst(
                    &mut self.types_consts_globals,
                    spirv::Op::TypeRuntimeArray,
                    &[rt, self.f32_t],
                );
                push_inst(
                    &mut self.annotations,
                    spirv::Op::Decorate,
                    &[rt, spirv::Decoration::ArrayStride.word(), 4],
                );
                self.rt_f32_t = Some(rt);
                rt
            }
            ElemType::Uvec4 => {
                if let Some(id) = self.rt_uvec4_t {
                    return id;
                }
                let rt = self.alloc_id();
                push_inst(
                    &mut self.types_consts_globals,
                    spirv::Op::TypeRuntimeArray,
                    &[rt, self.uvec4_t],
                );
                push_inst(
                    &mut self.annotations,
                    spirv::Op::Decorate,
                    &[rt, spirv::Decoration::ArrayStride.word(), 16],
                );
                self.rt_uvec4_t = Some(rt);
                rt
            }
            ElemType::Vec4 => {
                if let Some(id) = self.rt_vec4f32_t {
                    return id;
                }
                let rt = self.alloc_id();
                push_inst(
                    &mut self.types_consts_globals,
                    spirv::Op::TypeRuntimeArray,
                    &[rt, self.vec4f32_t],
                );
                push_inst(
                    &mut self.annotations,
                    spirv::Op::Decorate,
                    &[rt, spirv::Decoration::ArrayStride.word(), 16],
                );
                self.rt_vec4f32_t = Some(rt);
                rt
            }
        }
    }

    fn storage_buffer(&mut self, binding: u32, elem: ElemType, access: AccessMode) -> u32 {
        let rt_t = self.runtime_array_type(elem);
        let cache = match (elem, access) {
            (ElemType::U32, AccessMode::ReadOnly) => &mut self.ro_u32_buf_t,
            (ElemType::F16, AccessMode::ReadOnly) => &mut self.ro_f16_buf_t,
            (ElemType::F16, AccessMode::ReadWrite) => &mut self.rw_f16_buf_t,
            (ElemType::F32, AccessMode::ReadOnly) => &mut self.ro_f32_buf_t,
            (ElemType::F32, AccessMode::ReadWrite) => &mut self.rw_f32_buf_t,
            (ElemType::U32, AccessMode::ReadWrite) => &mut self.rw_u32_buf_t,
            (ElemType::Uvec4, AccessMode::ReadOnly) => &mut self.ro_uvec4_buf_t,
            (ElemType::Uvec4, AccessMode::ReadWrite) => &mut self.rw_uvec4_buf_t,
            (ElemType::Vec4, AccessMode::ReadOnly) => &mut self.ro_vec4f32_buf_t,
            (ElemType::Vec4, AccessMode::ReadWrite) => &mut self.rw_vec4f32_buf_t,
        };
        let struct_t = if let Some(id) = *cache {
            id
        } else {
            let s = self.make_sb_struct(rt_t, matches!(access, AccessMode::ReadOnly));
            *match (elem, access) {
                (ElemType::U32, AccessMode::ReadOnly) => &mut self.ro_u32_buf_t,
                (ElemType::F16, AccessMode::ReadOnly) => &mut self.ro_f16_buf_t,
                (ElemType::F16, AccessMode::ReadWrite) => &mut self.rw_f16_buf_t,
                (ElemType::F32, AccessMode::ReadOnly) => &mut self.ro_f32_buf_t,
                (ElemType::F32, AccessMode::ReadWrite) => &mut self.rw_f32_buf_t,
                (ElemType::U32, AccessMode::ReadWrite) => &mut self.rw_u32_buf_t,
                (ElemType::Uvec4, AccessMode::ReadOnly) => &mut self.ro_uvec4_buf_t,
                (ElemType::Uvec4, AccessMode::ReadWrite) => &mut self.rw_uvec4_buf_t,
                (ElemType::Vec4, AccessMode::ReadOnly) => &mut self.ro_vec4f32_buf_t,
                (ElemType::Vec4, AccessMode::ReadWrite) => &mut self.rw_vec4f32_buf_t,
            } = Some(s);
            s
        };

        let ptr_struct = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[
                ptr_struct,
                spirv::StorageClass::StorageBuffer.word(),
                struct_t,
            ],
        );
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[ptr_struct, var, spirv::StorageClass::StorageBuffer.word()],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[var, spirv::Decoration::DescriptorSet.word(), 0],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[var, spirv::Decoration::Binding.word(), binding],
        );
        self.record_entry_interface(var);
        var
    }

    fn make_sb_struct(&mut self, rt_t: u32, read_only: bool) -> u32 {
        let struct_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeStruct,
            &[struct_t, rt_t],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[struct_t, spirv::Decoration::Block.word()],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::MemberDecorate,
            &[struct_t, 0, spirv::Decoration::Offset.word(), 0],
        );
        if read_only {
            push_inst(
                &mut self.annotations,
                spirv::Op::MemberDecorate,
                &[struct_t, 0, spirv::Decoration::NonWritable.word()],
            );
        }
        struct_t
    }

    fn ptr_sb_u32(&mut self) -> u32 {
        if let Some(id) = self.ptr_sb_u32_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::StorageBuffer.word(), self.u32_t],
        );
        self.ptr_sb_u32_t = Some(id);
        id
    }

    fn ptr_sb_f32(&mut self) -> u32 {
        if let Some(id) = self.ptr_sb_f32_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::StorageBuffer.word(), self.f32_t],
        );
        self.ptr_sb_f32_t = Some(id);
        id
    }

    fn ptr_sb_uvec4(&mut self) -> u32 {
        if let Some(id) = self.ptr_sb_uvec4_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::StorageBuffer.word(), self.uvec4_t],
        );
        self.ptr_sb_uvec4_t = Some(id);
        id
    }

    fn ptr_sb_vec4f32(&mut self) -> u32 {
        if let Some(id) = self.ptr_sb_vec4f32_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[
                id,
                spirv::StorageClass::StorageBuffer.word(),
                self.vec4f32_t,
            ],
        );
        self.ptr_sb_vec4f32_t = Some(id);
        id
    }

    fn workgroup_f32_array(&mut self, len: u32) -> u32 {
        let len_c = self.const_u32(len);
        let arr_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeArray,
            &[arr_t, self.f32_t, len_c],
        );
        let ptr_arr = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[ptr_arr, spirv::StorageClass::Workgroup.word(), arr_t],
        );
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[ptr_arr, var, spirv::StorageClass::Workgroup.word()],
        );
        self.record_entry_interface(var);
        var
    }

    fn workgroup_vec4_array(&mut self, len: u32) -> u32 {
        let len_c = self.const_u32(len);
        let arr_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeArray,
            &[arr_t, self.vec4f32_t, len_c],
        );
        let ptr_arr = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[ptr_arr, spirv::StorageClass::Workgroup.word(), arr_t],
        );
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[ptr_arr, var, spirv::StorageClass::Workgroup.word()],
        );
        self.record_entry_interface(var);
        var
    }

    fn workgroup_uvec4_array(&mut self, len: u32) -> u32 {
        let len_c = self.const_u32(len);
        let arr_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeArray,
            &[arr_t, self.uvec4_t, len_c],
        );
        let ptr_arr = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[ptr_arr, spirv::StorageClass::Workgroup.word(), arr_t],
        );
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[ptr_arr, var, spirv::StorageClass::Workgroup.word()],
        );
        self.record_entry_interface(var);
        var
    }

    fn add_capability(&mut self, cap: spirv::Capability) {
        push_inst(&mut self.capabilities, spirv::Op::Capability, &[cap.word()]);
    }

    fn add_extension(&mut self, name: &str) {
        push_inst(
            &mut self.extensions,
            spirv::Op::Extension,
            &encode_string(name),
        );
    }

    fn set_memory_model_vulkan(&mut self) {
        self.add_capability(spirv::Capability::VulkanMemoryModel);
        self.memory_model_kind = spirv::MemoryModel::Vulkan;
        self.memory_model.clear();
        push_inst(
            &mut self.memory_model,
            spirv::Op::MemoryModel,
            &[
                spirv::AddressingModel::Logical.word(),
                spirv::MemoryModel::Vulkan.word(),
            ],
        );
    }

    fn emit_non_private_load(&mut self, res_t: u32, ptr: u32) -> u32 {
        let val = self.alloc_id();
        if self.memory_model_kind == spirv::MemoryModel::Vulkan {
            push_inst(
                &mut self.fn_body,
                spirv::Op::Load,
                &[
                    res_t,
                    val,
                    ptr,
                    spirv::MemoryAccess::NON_PRIVATE_POINTER.bits(),
                ],
            );
        } else {
            push_inst(&mut self.fn_body, spirv::Op::Load, &[res_t, val, ptr]);
        }
        val
    }

    fn emit_non_private_store(&mut self, ptr: u32, val: u32) {
        if self.memory_model_kind == spirv::MemoryModel::Vulkan {
            push_inst(
                &mut self.fn_body,
                spirv::Op::Store,
                &[ptr, val, spirv::MemoryAccess::NON_PRIVATE_POINTER.bits()],
            );
        } else {
            push_inst(&mut self.fn_body, spirv::Op::Store, &[ptr, val]);
        }
    }

    fn enable_fp16_storage_and_arith(&mut self) {
        self.add_capability(spirv::Capability::Float16);
        self.add_capability(spirv::Capability::StorageBuffer16BitAccess);
        let _ = self.f16_type();
    }

    fn enable_coopmat_khr(&mut self) {
        self.enable_fp16_storage_and_arith();
        self.add_capability(spirv::Capability::CooperativeMatrixKHR);
        self.add_extension("SPV_KHR_cooperative_matrix");
        self.set_memory_model_vulkan();
    }

    fn f16_type(&mut self) -> u32 {
        if let Some(id) = self.f16_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeFloat,
            &[id, 16],
        );
        self.f16_t = Some(id);
        id
    }

    fn ptr_sb_f16(&mut self) -> u32 {
        if let Some(id) = self.ptr_sb_f16_t {
            return id;
        }
        let f16_t = self.f16_type();
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::StorageBuffer.word(), f16_t],
        );
        self.ptr_sb_f16_t = Some(id);
        id
    }

    fn ptr_wg_f16(&mut self) -> u32 {
        if let Some(id) = self.ptr_wg_f16_t {
            return id;
        }
        let f16_t = self.f16_type();
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::Workgroup.word(), f16_t],
        );
        self.ptr_wg_f16_t = Some(id);
        id
    }

    fn workgroup_f16_array(&mut self, len: u32) -> u32 {
        let len_c = self.const_u32(len);
        let f16_t = self.f16_type();
        let arr_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeArray,
            &[arr_t, f16_t, len_c],
        );
        let ptr_arr = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[ptr_arr, spirv::StorageClass::Workgroup.word(), arr_t],
        );
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[ptr_arr, var, spirv::StorageClass::Workgroup.word()],
        );
        self.record_entry_interface(var);
        var
    }

    fn store_wg_f16(&mut self, wg_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_wg_f16();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, wg_var, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn load_wg_f16(&mut self, wg_var: u32, idx: u32) -> u32 {
        let f16_t = self.f16_type();
        let ptr_t = self.ptr_wg_f16();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, wg_var, idx],
        );
        self.emit_non_private_load(f16_t, ptr)
    }

    fn load_sb_f16(&mut self, buf_var: u32, idx: u32) -> u32 {
        let f16_t = self.f16_type();
        let ptr_t = self.ptr_sb_f16();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_load(f16_t, ptr)
    }

    fn store_sb_f16(&mut self, buf_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_sb_f16();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn wg_elem_ptr(&mut self, ptr_t: u32, wg_var: u32, idx: u32) -> u32 {
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, wg_var, idx],
        );
        ptr
    }

    fn f32_to_f16(&mut self, val_f32: u32) -> u32 {
        let f16_t = self.f16_type();
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::FConvert,
            &[f16_t, id, val_f32],
        );
        id
    }

    fn f16_to_f32(&mut self, val_f16: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::FConvert,
            &[self.f32_t, id, val_f16],
        );
        id
    }

    fn type_coop_matrix(
        &mut self,
        elem_t: u32,
        scope: spirv::Scope,
        rows: u32,
        cols: u32,
        use_kind: spirv::CooperativeMatrixUse,
    ) -> u32 {
        let scope_c = self.const_u32(scope.word());
        let rows_c = self.const_u32(rows);
        let cols_c = self.const_u32(cols);
        let use_c = self.const_u32(use_kind.word());
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeCooperativeMatrixKHR,
            &[id, elem_t, scope_c, rows_c, cols_c, use_c],
        );
        id
    }

    fn coop_matrix_load(&mut self, mat_t: u32, ptr: u32, stride_elems: u32) -> u32 {
        let layout_c = self.const_u32(spirv::CooperativeMatrixLayout::RowMajorKHR.word());
        let id = self.alloc_id();
        if self.memory_model_kind == spirv::MemoryModel::Vulkan {
            push_inst(
                &mut self.fn_body,
                spirv::Op::CooperativeMatrixLoadKHR,
                &[
                    mat_t,
                    id,
                    ptr,
                    layout_c,
                    stride_elems,
                    spirv::MemoryAccess::NON_PRIVATE_POINTER.bits(),
                ],
            );
        } else {
            push_inst(
                &mut self.fn_body,
                spirv::Op::CooperativeMatrixLoadKHR,
                &[mat_t, id, ptr, layout_c, stride_elems],
            );
        }
        id
    }

    fn coop_matrix_store(&mut self, ptr: u32, mat_val: u32, stride_elems: u32) {
        let layout_c = self.const_u32(spirv::CooperativeMatrixLayout::RowMajorKHR.word());
        if self.memory_model_kind == spirv::MemoryModel::Vulkan {
            push_inst(
                &mut self.fn_body,
                spirv::Op::CooperativeMatrixStoreKHR,
                &[
                    ptr,
                    mat_val,
                    layout_c,
                    stride_elems,
                    spirv::MemoryAccess::NON_PRIVATE_POINTER.bits(),
                ],
            );
        } else {
            push_inst(
                &mut self.fn_body,
                spirv::Op::CooperativeMatrixStoreKHR,
                &[ptr, mat_val, layout_c, stride_elems],
            );
        }
    }

    fn coop_matrix_mul_add(&mut self, acc_t: u32, mat_a: u32, mat_b: u32, mat_c: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::CooperativeMatrixMulAddKHR,
            &[acc_t, id, mat_a, mat_b, mat_c],
        );
        id
    }

    fn local_coop_matrix_var(&mut self, mat_t: u32) -> u32 {
        let ptr_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[ptr_t, spirv::StorageClass::Function.word(), mat_t],
        );
        let var = self.alloc_id();
        push_inst(
            &mut self.fn_header,
            spirv::Op::Variable,
            &[ptr_t, var, spirv::StorageClass::Function.word()],
        );
        var
    }

    fn load_var(&mut self, res_t: u32, var: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Load, &[res_t, id, var]);
        id
    }

    fn workgroup_u32_array(&mut self, len: u32) -> u32 {
        let len_c = self.const_u32(len);
        let arr_t = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypeArray,
            &[arr_t, self.u32_t, len_c],
        );
        let ptr_arr = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[ptr_arr, spirv::StorageClass::Workgroup.word(), arr_t],
        );
        let var = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::Variable,
            &[ptr_arr, var, spirv::StorageClass::Workgroup.word()],
        );
        self.record_entry_interface(var);
        var
    }

    fn ptr_wg_u32(&mut self) -> u32 {
        if let Some(id) = self.ptr_wg_u32_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::Workgroup.word(), self.u32_t],
        );
        self.ptr_wg_u32_t = Some(id);
        id
    }

    fn load_wg_u32(&mut self, arr_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_wg_u32();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_load(self.u32_t, ptr)
    }

    fn store_wg_u32(&mut self, arr_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_wg_u32();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn store_sb_u32(&mut self, buf_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_sb_u32();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn local_u32_var(&mut self) -> u32 {
        let ptr_t = if let Some(id) = self.ptr_fn_u32_t {
            id
        } else {
            let id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                spirv::Op::TypePointer,
                &[id, spirv::StorageClass::Function.word(), self.u32_t],
            );
            self.ptr_fn_u32_t = Some(id);
            id
        };
        let var = self.alloc_id();
        push_inst(
            &mut self.fn_header,
            spirv::Op::Variable,
            &[ptr_t, var, spirv::StorageClass::Function.word()],
        );
        var
    }

    fn load_var_u32(&mut self, var: u32) -> u32 {
        let val = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Load, &[self.u32_t, val, var]);
        val
    }

    fn local_i32_var(&mut self) -> u32 {
        let ptr_t = if let Some(id) = self.ptr_fn_i32_t {
            id
        } else {
            let id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                spirv::Op::TypePointer,
                &[id, spirv::StorageClass::Function.word(), self.i32_t],
            );
            self.ptr_fn_i32_t = Some(id);
            id
        };
        let var = self.alloc_id();
        push_inst(
            &mut self.fn_header,
            spirv::Op::Variable,
            &[ptr_t, var, spirv::StorageClass::Function.word()],
        );
        var
    }

    fn load_var_i32(&mut self, var: u32) -> u32 {
        let val = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Load, &[self.i32_t, val, var]);
        val
    }

    fn ptr_wg_f32(&mut self) -> u32 {
        if let Some(id) = self.ptr_wg_f32_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::Workgroup.word(), self.f32_t],
        );
        self.ptr_wg_f32_t = Some(id);
        id
    }

    fn ptr_wg_uvec4(&mut self) -> u32 {
        if let Some(id) = self.ptr_wg_uvec4_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::Workgroup.word(), self.uvec4_t],
        );
        self.ptr_wg_uvec4_t = Some(id);
        id
    }

    fn ptr_wg_vec4f32(&mut self) -> u32 {
        if let Some(id) = self.ptr_wg_vec4f32_t {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            spirv::Op::TypePointer,
            &[id, spirv::StorageClass::Workgroup.word(), self.vec4f32_t],
        );
        self.ptr_wg_vec4f32_t = Some(id);
        id
    }

    fn local_f32_var(&mut self) -> u32 {
        let ptr_t = if let Some(id) = self.ptr_fn_f32_t {
            id
        } else {
            let id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                spirv::Op::TypePointer,
                &[id, spirv::StorageClass::Function.word(), self.f32_t],
            );
            self.ptr_fn_f32_t = Some(id);
            id
        };
        let var = self.alloc_id();
        push_inst(
            &mut self.fn_header,
            spirv::Op::Variable,
            &[ptr_t, var, spirv::StorageClass::Function.word()],
        );
        var
    }

    fn load_var_f32(&mut self, var: u32) -> u32 {
        let val = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Load, &[self.f32_t, val, var]);
        val
    }

    fn local_uvec4_var(&mut self) -> u32 {
        let ptr_t = if let Some(id) = self.ptr_fn_uvec4_t {
            id
        } else {
            let id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                spirv::Op::TypePointer,
                &[id, spirv::StorageClass::Function.word(), self.uvec4_t],
            );
            self.ptr_fn_uvec4_t = Some(id);
            id
        };
        let var = self.alloc_id();
        push_inst(
            &mut self.fn_header,
            spirv::Op::Variable,
            &[ptr_t, var, spirv::StorageClass::Function.word()],
        );
        var
    }

    fn load_var_uvec4(&mut self, var: u32) -> u32 {
        let val = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::Load,
            &[self.uvec4_t, val, var],
        );
        val
    }

    fn local_vec4_var(&mut self) -> u32 {
        let ptr_t = if let Some(id) = self.ptr_fn_vec4f32_t {
            id
        } else {
            let id = self.alloc_id();
            push_inst(
                &mut self.types_consts_globals,
                spirv::Op::TypePointer,
                &[id, spirv::StorageClass::Function.word(), self.vec4f32_t],
            );
            self.ptr_fn_vec4f32_t = Some(id);
            id
        };
        let var = self.alloc_id();
        push_inst(
            &mut self.fn_header,
            spirv::Op::Variable,
            &[ptr_t, var, spirv::StorageClass::Function.word()],
        );
        var
    }

    fn load_var_vec4(&mut self, var: u32) -> u32 {
        let val = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::Load,
            &[self.vec4f32_t, val, var],
        );
        val
    }

    fn store_var(&mut self, var: u32, val: u32) {
        push_inst(&mut self.fn_body, spirv::Op::Store, &[var, val]);
    }

    fn load_push(&mut self, push_var: u32, member_idx: u32) -> u32 {
        let ptr_t = self.ptr_push_u32_t.unwrap_or(0);
        let idx_c = self.const_u32(member_idx);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, push_var, idx_c],
        );
        let val = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Load, &[self.u32_t, val, ptr]);
        val
    }

    fn load_sb_u32(&mut self, buf_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_sb_u32();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_load(self.u32_t, ptr)
    }

    fn load_sb_f32(&mut self, buf_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_sb_f32();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_load(self.f32_t, ptr)
    }

    fn store_sb_f32(&mut self, buf_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_sb_f32();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn load_sb_uvec4(&mut self, buf_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_sb_uvec4();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_load(self.uvec4_t, ptr)
    }

    fn load_sb_vec4(&mut self, buf_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_sb_vec4f32();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_load(self.vec4f32_t, ptr)
    }

    fn store_sb_vec4(&mut self, buf_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_sb_vec4f32();
        let zero = self.const_u32(0);
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, buf_var, zero, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn composite_extract(&mut self, res_t: u32, composite: u32, index: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::CompositeExtract,
            &[res_t, id, composite, index],
        );
        id
    }

    fn composite_construct(&mut self, res_t: u32, components: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + components.len());
        ops.push(res_t);
        ops.push(id);
        ops.extend_from_slice(components);
        push_inst(&mut self.fn_body, spirv::Op::CompositeConstruct, &ops);
        id
    }

    fn load_wg_f32(&mut self, arr_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_wg_f32();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_load(self.f32_t, ptr)
    }

    fn store_wg_f32(&mut self, arr_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_wg_f32();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn load_wg_uvec4(&mut self, arr_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_wg_uvec4();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_load(self.uvec4_t, ptr)
    }

    fn store_wg_uvec4(&mut self, arr_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_wg_uvec4();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn load_wg_vec4(&mut self, arr_var: u32, idx: u32) -> u32 {
        let ptr_t = self.ptr_wg_vec4f32();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_load(self.vec4f32_t, ptr)
    }

    fn store_wg_vec4(&mut self, arr_var: u32, idx: u32, val: u32) {
        let ptr_t = self.ptr_wg_vec4f32();
        let ptr = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::AccessChain,
            &[ptr_t, ptr, arr_var, idx],
        );
        self.emit_non_private_store(ptr, val);
    }

    fn binop(&mut self, op: spirv::Op, res_t: u32, lhs: u32, rhs: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(&mut self.fn_body, op, &[res_t, id, lhs, rhs]);
        id
    }

    fn uadd(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::IAdd, self.u32_t, a, b)
    }

    fn umul(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::IMul, self.u32_t, a, b)
    }

    fn udiv(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::UDiv, self.u32_t, a, b)
    }

    fn iadd(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::IAdd, self.i32_t, a, b)
    }

    fn isub(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::ISub, self.i32_t, a, b)
    }

    fn imul(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::IMul, self.i32_t, a, b)
    }

    fn uand(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::BitwiseAnd, self.u32_t, a, b)
    }

    fn uor(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::BitwiseOr, self.u32_t, a, b)
    }

    fn uxor(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::BitwiseXor, self.u32_t, a, b)
    }

    fn ushl(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::ShiftLeftLogical, self.u32_t, a, b)
    }

    fn usub(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::ISub, self.u32_t, a, b)
    }

    fn ushr(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::ShiftRightLogical, self.u32_t, a, b)
    }

    fn ishl(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::ShiftLeftLogical, self.i32_t, a, b)
    }

    fn ishr_arith(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::ShiftRightArithmetic, self.i32_t, a, b)
    }

    fn u_lt(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::ULessThan, self.bool_t, a, b)
    }

    fn u_ge(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::UGreaterThanEqual, self.bool_t, a, b)
    }

    fn u_eq(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::IEqual, self.bool_t, a, b)
    }

    fn f_eq(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::FOrdEqual, self.bool_t, a, b)
    }

    fn f_lt(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::FOrdLessThan, self.bool_t, a, b)
    }

    fn f_gt(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::FOrdGreaterThan, self.bool_t, a, b)
    }

    fn f_ge(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::FOrdGreaterThanEqual, self.bool_t, a, b)
    }

    fn u_ne(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::INotEqual, self.bool_t, a, b)
    }

    fn logical_and(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::LogicalAnd, self.bool_t, a, b)
    }

    fn logical_or(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::LogicalOr, self.bool_t, a, b)
    }

    fn logical_eq(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::LogicalEqual, self.bool_t, a, b)
    }

    fn select(&mut self, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Select, &[ty, id, cond, t, f]);
        id
    }

    fn bitcast(&mut self, dst_t: u32, src: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(&mut self.fn_body, spirv::Op::Bitcast, &[dst_t, id, src]);
        id
    }

    fn i32_to_f32(&mut self, val: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::ConvertSToF,
            &[self.f32_t, id, val],
        );
        id
    }

    fn u32_to_f32(&mut self, val: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::ConvertUToF,
            &[self.f32_t, id, val],
        );
        id
    }

    fn f32_to_i32(&mut self, val: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::ConvertFToS,
            &[self.i32_t, id, val],
        );
        id
    }

    fn fadd_nc(&mut self, a: u32, b: u32) -> u32 {
        let id = self.binop(spirv::Op::FAdd, self.f32_t, a, b);
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[id, spirv::Decoration::NoContraction.word()],
        );
        id
    }

    fn fsub_nc(&mut self, a: u32, b: u32) -> u32 {
        let id = self.binop(spirv::Op::FSub, self.f32_t, a, b);
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[id, spirv::Decoration::NoContraction.word()],
        );
        id
    }

    fn fmul_nc(&mut self, a: u32, b: u32) -> u32 {
        let id = self.binop(spirv::Op::FMul, self.f32_t, a, b);
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[id, spirv::Decoration::NoContraction.word()],
        );
        id
    }

    fn fadd_vec4_nc(&mut self, a: u32, b: u32) -> u32 {
        let id = self.binop(spirv::Op::FAdd, self.vec4f32_t, a, b);
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[id, spirv::Decoration::NoContraction.word()],
        );
        id
    }

    fn fmul_vec4_nc(&mut self, a: u32, b: u32) -> u32 {
        let id = self.binop(spirv::Op::FMul, self.vec4f32_t, a, b);
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[id, spirv::Decoration::NoContraction.word()],
        );
        id
    }

    fn fdiv(&mut self, a: u32, b: u32) -> u32 {
        self.binop(spirv::Op::FDiv, self.f32_t, a, b)
    }

    fn glsl1(&mut self, res_t: u32, glsl_op: spirv::GlslStd450Op, a: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::ExtInst,
            &[res_t, id, self.glsl_id, glsl_op.word(), a],
        );
        id
    }

    fn glsl2(&mut self, res_t: u32, glsl_op: spirv::GlslStd450Op, a: u32, b: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::ExtInst,
            &[res_t, id, self.glsl_id, glsl_op.word(), a, b],
        );
        id
    }

    fn fma(&mut self, a: u32, b: u32, c: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::ExtInst,
            &[
                self.f32_t,
                id,
                self.glsl_id,
                spirv::GlslStd450Op::Fma.word(),
                a,
                b,
                c,
            ],
        );
        push_inst(
            &mut self.annotations,
            spirv::Op::Decorate,
            &[id, spirv::Decoration::NoContraction.word()],
        );
        id
    }

    fn f_abs(&mut self, a: u32) -> u32 {
        self.glsl1(self.f32_t, spirv::GlslStd450Op::FAbs, a)
    }

    fn f_floor(&mut self, a: u32) -> u32 {
        self.glsl1(self.f32_t, spirv::GlslStd450Op::Floor, a)
    }

    fn f_exp(&mut self, a: u32) -> u32 {
        self.glsl1(self.f32_t, spirv::GlslStd450Op::Exp, a)
    }

    fn f_log(&mut self, a: u32) -> u32 {
        self.glsl1(self.f32_t, spirv::GlslStd450Op::Log, a)
    }

    fn f_sqrt(&mut self, a: u32) -> u32 {
        self.glsl1(self.f32_t, spirv::GlslStd450Op::Sqrt, a)
    }

    fn f_max(&mut self, a: u32, b: u32) -> u32 {
        self.glsl2(self.f32_t, spirv::GlslStd450Op::FMax, a, b)
    }

    fn s_min(&mut self, a: u32, b: u32) -> u32 {
        self.glsl2(self.i32_t, spirv::GlslStd450Op::SMin, a, b)
    }

    fn s_max(&mut self, a: u32, b: u32) -> u32 {
        self.glsl2(self.i32_t, spirv::GlslStd450Op::SMax, a, b)
    }

    fn unpack_half_pair(&mut self, u32_val: u32) -> (u32, u32) {
        let vec2 = self.glsl1(self.vec2f32_t, spirv::GlslStd450Op::UnpackHalf2x16, u32_val);
        let lo = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::CompositeExtract,
            &[self.f32_t, lo, vec2, 0],
        );
        let hi = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::CompositeExtract,
            &[self.f32_t, hi, vec2, 1],
        );
        (lo, hi)
    }

    fn unpack_half_low(&mut self, u32_val: u32) -> u32 {
        self.unpack_half_pair(u32_val).0
    }

    fn round_f16_bits(&mut self, val: u32) -> u32 {
        let bits = self.bitcast(self.u32_t, val);
        let mask_abs = self.const_u32(0x7FFF_FFFF);
        let abs_bits = self.uand(bits, mask_abs);
        let abs_val = self.bitcast(self.f32_t, abs_bits);
        let c_up = self.const_f32(f32::from_bits(0x7780_0000));
        let c_down = self.const_f32(f32::from_bits(0x0880_0000));
        let t1 = self.fmul_nc(abs_val, c_up);
        let base0 = self.fmul_nc(t1, c_down);

        let doubled = self.uadd(bits, bits);
        let mask_exp = self.const_u32(0xFF00_0000);
        let min_exp = self.const_u32(0x7100_0000);
        let exp_masked = self.uand(doubled, mask_exp);
        let exp_lt = self.u_lt(exp_masked, min_exp);
        let exp_bias = self.select(self.u32_t, exp_lt, min_exp, exp_masked);
        let c1 = self.const_u32(1);
        let bias_half = self.ushr(exp_bias, c1);
        let c_add_bias = self.const_u32(0x0780_0000);
        let bias_bits = self.uadd(bias_half, c_add_bias);
        let bias_f = self.bitcast(self.f32_t, bias_bits);

        let base = self.fadd_nc(base0, bias_f);
        let rounded = self.bitcast(self.u32_t, base);
        let c13 = self.const_u32(13);
        let mask_7c00 = self.const_u32(0x7C00);
        let mask_0fff = self.const_u32(0x0FFF);
        let r_shr13 = self.ushr(rounded, c13);
        let hi_part = self.uand(r_shr13, mask_7c00);
        let lo_part = self.uand(rounded, mask_0fff);
        let mag_norm = self.uadd(hi_part, lo_part);

        let is_nan = self.u_lt(mask_exp, doubled);
        let c_nan = self.const_u32(0x7E00);
        let magnitude = self.select(self.u32_t, is_nan, c_nan, mag_norm);

        let c16 = self.const_u32(16);
        let mask_sign = self.const_u32(0x8000);
        let sign_shr = self.ushr(bits, c16);
        let sign_bit = self.uand(sign_shr, mask_sign);
        self.uor(sign_bit, magnitude)
    }

    fn round_f16(&mut self, val: u32) -> u32 {
        let half_u16 = self.round_f16_bits(val);
        self.unpack_half_low(half_u16)
    }

    fn sdot_packed(&mut self, a_u32: u32, b_u32: u32) -> u32 {
        // Adreno X2 erratum workaround: route OpSDot inputs through Function-scoped OpVariable
        // register copies so LDS-loaded values are never consumed directly as OpSDot operands.
        let (va, vb) = if let Some(vars) = self.sdot_tmp_vars {
            vars
        } else {
            let vars = (self.local_u32_var(), self.local_u32_var());
            self.sdot_tmp_vars = Some(vars);
            vars
        };
        self.store_var(va, a_u32);
        self.store_var(vb, b_u32);
        let a_reg = self.load_var_u32(va);
        let b_reg = self.load_var_u32(vb);
        let a_i = self.bitcast(self.i32_t, a_reg);
        let b_i = self.bitcast(self.i32_t, b_reg);
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::SDot,
            &[
                self.i32_t,
                id,
                a_i,
                b_i,
                spirv::PackedVectorFormat::PackedVectorFormat4x8Bit.word(),
            ],
        );
        id
    }

    const fn uses_subgroup_shuffle(&self) -> bool {
        self.use_subgroup_shuffle
    }

    fn subgroup_shuffle(&mut self, res_t: u32, val: u32, lane_id: u32) -> u32 {
        let scope = self.const_u32(spirv::Scope::Subgroup.word());
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::GroupNonUniformShuffle,
            &[res_t, id, scope, val, lane_id],
        );
        id
    }

    fn subgroup_shuffle_xor(&mut self, res_t: u32, val: u32, mask: u32) -> u32 {
        let scope = self.const_u32(spirv::Scope::Subgroup.word());
        let mask_c = self.const_u32(mask);
        let id = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::GroupNonUniformShuffleXor,
            &[res_t, id, scope, val, mask_c],
        );
        id
    }

    fn workgroup_barrier(&mut self) {
        let scope = self.const_u32(spirv::Scope::Workgroup.word());
        let sem = self.const_u32(
            (spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY)
                .bits(),
        );
        push_inst(
            &mut self.fn_body,
            spirv::Op::ControlBarrier,
            &[scope, scope, sem],
        );
    }

    fn emit_if<F>(&mut self, cond: u32, then_fn: F)
    where
        F: FnOnce(&mut Self),
    {
        let then_lbl = self.alloc_id();
        let merge_lbl = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::SelectionMerge,
            &[merge_lbl, spirv::SelectionControl::NONE.bits()],
        );
        push_inst(
            &mut self.fn_body,
            spirv::Op::BranchConditional,
            &[cond, then_lbl, merge_lbl],
        );
        push_inst(&mut self.fn_body, spirv::Op::Label, &[then_lbl]);
        self.current_label = then_lbl;
        then_fn(self);
        push_inst(&mut self.fn_body, spirv::Op::Branch, &[merge_lbl]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[merge_lbl]);
        self.current_label = merge_lbl;
    }

    fn emit_if_else<F, G>(&mut self, cond: u32, then_fn: F, else_fn: G)
    where
        F: FnOnce(&mut Self),
        G: FnOnce(&mut Self),
    {
        let then_lbl = self.alloc_id();
        let else_lbl = self.alloc_id();
        let merge_lbl = self.alloc_id();
        push_inst(
            &mut self.fn_body,
            spirv::Op::SelectionMerge,
            &[merge_lbl, spirv::SelectionControl::NONE.bits()],
        );
        push_inst(
            &mut self.fn_body,
            spirv::Op::BranchConditional,
            &[cond, then_lbl, else_lbl],
        );
        push_inst(&mut self.fn_body, spirv::Op::Label, &[then_lbl]);
        self.current_label = then_lbl;
        then_fn(self);
        push_inst(&mut self.fn_body, spirv::Op::Branch, &[merge_lbl]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[else_lbl]);
        self.current_label = else_lbl;
        else_fn(self);
        push_inst(&mut self.fn_body, spirv::Op::Branch, &[merge_lbl]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[merge_lbl]);
        self.current_label = merge_lbl;
    }

    fn emit_for_range<F>(&mut self, init: u32, limit: u32, step: u32, body_fn: F)
    where
        F: FnOnce(&mut Self, u32),
    {
        let preheader = self.current_label;
        let header = self.alloc_id();
        let body = self.alloc_id();
        let cont_lbl = self.alloc_id();
        let merge = self.alloc_id();
        let idx = self.alloc_id();
        let next_idx = self.alloc_id();

        push_inst(&mut self.fn_body, spirv::Op::Branch, &[header]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[header]);
        push_inst(
            &mut self.fn_body,
            spirv::Op::Phi,
            &[self.u32_t, idx, init, preheader, next_idx, cont_lbl],
        );
        let loop_cond = self.u_lt(idx, limit);
        push_inst(
            &mut self.fn_body,
            spirv::Op::LoopMerge,
            &[merge, cont_lbl, spirv::LoopControl::NONE.bits()],
        );
        push_inst(
            &mut self.fn_body,
            spirv::Op::BranchConditional,
            &[loop_cond, body, merge],
        );
        push_inst(&mut self.fn_body, spirv::Op::Label, &[body]);
        self.current_label = body;
        body_fn(self, idx);
        push_inst(&mut self.fn_body, spirv::Op::Branch, &[cont_lbl]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[cont_lbl]);
        push_inst(
            &mut self.fn_body,
            spirv::Op::IAdd,
            &[self.u32_t, next_idx, idx, step],
        );
        push_inst(&mut self.fn_body, spirv::Op::Branch, &[header]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[merge]);
        self.current_label = merge;
    }

    fn emit_while<C, F>(&mut self, cond_fn: C, body_fn: F)
    where
        C: FnOnce(&mut Self) -> u32,
        F: FnOnce(&mut Self),
    {
        let header = self.alloc_id();
        let body = self.alloc_id();
        let cont_lbl = self.alloc_id();
        let merge = self.alloc_id();

        push_inst(&mut self.fn_body, spirv::Op::Branch, &[header]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[header]);
        self.current_label = header;
        let cond = cond_fn(self);
        push_inst(
            &mut self.fn_body,
            spirv::Op::LoopMerge,
            &[merge, cont_lbl, spirv::LoopControl::NONE.bits()],
        );
        push_inst(
            &mut self.fn_body,
            spirv::Op::BranchConditional,
            &[cond, body, merge],
        );
        push_inst(&mut self.fn_body, spirv::Op::Label, &[body]);
        self.current_label = body;
        body_fn(self);
        push_inst(&mut self.fn_body, spirv::Op::Branch, &[cont_lbl]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[cont_lbl]);
        push_inst(&mut self.fn_body, spirv::Op::Branch, &[header]);
        push_inst(&mut self.fn_body, spirv::Op::Label, &[merge]);
        self.current_label = merge;
    }
}

/// Returns `true` when the active kernel path uses `OpSDot` (`SPV_KHR_integer_dot_product`).
#[must_use]
pub const fn path_uses_sdot(path: ProjectionKernelPath) -> bool {
    matches!(path, ProjectionKernelPath::IntegerDotPacked4x8)
}

/// Computes the canonical lowercase hex SHA-256 digest of a SPIR-V word sequence.
///
/// # Errors
/// Returns [`Error::InvalidInput`] if hashing fails.
pub fn shader_digest(words: &[u32]) -> Result<String, Error> {
    let mut hasher = Hasher::new().map_err(|err| Error::InvalidInput(err.to_string()))?;
    for &word in words {
        hasher
            .update(&word.to_le_bytes())
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
    }
    let digest = hasher
        .finish()
        .map_err(|err| Error::InvalidInput(err.to_string()))?;
    Ok(const_hex::encode(digest))
}

fn load_u32_at_hw(b: &mut ShaderBuilder, weights_buf: u32, hw_idx: u32) -> u32 {
    let one = b.const_u32(1);
    let zero = b.const_u32(0);
    let sixteen = b.const_u32(16);
    let word_idx = b.ushr(hw_idx, one);
    let next_word = b.uadd(word_idx, one);
    let w0 = b.load_sb_u32(weights_buf, word_idx);
    let w1 = b.load_sb_u32(weights_buf, next_word);
    let odd_bit = b.uand(hw_idx, one);
    let is_odd = b.u_ne(odd_bit, zero);
    let hi = b.ushr(w0, sixteen);
    let lo = b.ushl(w1, sixteen);
    let shifted = b.uor(hi, lo);
    b.select(b.u32_t, is_odd, shifted, w0)
}

fn swar_pack_4x2bit_to_4xi8(b: &mut ShaderBuilder, raw_byte: u32) -> u32 {
    let m0 = b.const_u32(0x03);
    let m1 = b.const_u32(0x0C);
    let m2 = b.const_u32(0x30);
    let m3 = b.const_u32(0xC0);
    let s1 = b.const_u32(6);
    let s2 = b.const_u32(12);
    let s3 = b.const_u32(18);
    let p0 = b.uand(raw_byte, m0);
    let t1 = b.uand(raw_byte, m1);
    let p1 = b.ushl(t1, s1);
    let t2 = b.uand(raw_byte, m2);
    let p2 = b.ushl(t2, s2);
    let t3 = b.uand(raw_byte, m3);
    let p3 = b.ushl(t3, s3);
    let p01 = b.uor(p0, p1);
    let p23 = b.uor(p2, p3);
    let lanes = b.uor(p01, p23);
    swar_bias_minus_one(b, lanes)
}

fn swar_bias_minus_one(b: &mut ShaderBuilder, packed_unsigned_4bytes: u32) -> u32 {
    let bias_7f = b.const_u32(0x7F7F_7F7F);
    let sign_80 = b.const_u32(0x8080_8080);
    let added = b.uadd(packed_unsigned_4bytes, bias_7f);
    b.uxor(added, sign_80)
}

fn unpack_2bit_byte_to_i32_weights(b: &mut ShaderBuilder, raw_byte: u32) -> [u32; 4] {
    let m = b.const_u32(3);
    let two = b.const_u32(2);
    let four = b.const_u32(4);
    let six = b.const_u32(6);
    let i_one = b.const_i32(1);

    let d0 = b.uand(raw_byte, m);
    let d1s = b.ushr(raw_byte, two);
    let d1 = b.uand(d1s, m);
    let d2s = b.ushr(raw_byte, four);
    let d2 = b.uand(d2s, m);
    let d3s = b.ushr(raw_byte, six);
    let d3 = b.uand(d3s, m);

    let d0_i = b.bitcast(b.i32_t, d0);
    let d1_i = b.bitcast(b.i32_t, d1);
    let d2_i = b.bitcast(b.i32_t, d2);
    let d3_i = b.bitcast(b.i32_t, d3);

    [
        b.isub(d0_i, i_one),
        b.isub(d1_i, i_one),
        b.isub(d2_i, i_one),
        b.isub(d3_i, i_one),
    ]
}

fn portable_dot4_from_2bit_byte(b: &mut ShaderBuilder, raw_byte: u32, act_u32: u32) -> u32 {
    let weights = unpack_2bit_byte_to_i32_weights(b, raw_byte);
    portable_dot4_i32_weights(b, weights, act_u32)
}

fn unpack_packed_trits_to_i32_weights(b: &mut ShaderBuilder, lanes: u32) -> [u32; 4] {
    let mask = b.const_u32(0x03);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let i_one = b.const_i32(1);

    let d0 = b.uand(lanes, mask);
    let d1s = b.ushr(lanes, c8);
    let d1 = b.uand(d1s, mask);
    let d2s = b.ushr(lanes, c16);
    let d2 = b.uand(d2s, mask);
    let d3 = b.ushr(lanes, c24);

    let d0_i = b.bitcast(b.i32_t, d0);
    let d1_i = b.bitcast(b.i32_t, d1);
    let d2_i = b.bitcast(b.i32_t, d2);
    let d3_i = b.bitcast(b.i32_t, d3);

    [
        b.isub(d0_i, i_one),
        b.isub(d1_i, i_one),
        b.isub(d2_i, i_one),
        b.isub(d3_i, i_one),
    ]
}

fn portable_dot4_from_packed_trits(b: &mut ShaderBuilder, lanes: u32, act_u32: u32) -> u32 {
    let weights = unpack_packed_trits_to_i32_weights(b, lanes);
    portable_dot4_i32_weights(b, weights, act_u32)
}

fn unpack_packed4_s8_to_i32(b: &mut ShaderBuilder, packed_u32: u32) -> [u32; 4] {
    let xi = b.bitcast(b.i32_t, packed_u32);
    let c24 = b.const_u32(24);
    let c16 = b.const_u32(16);
    let c8 = b.const_u32(8);

    let s0 = b.ishl(xi, c24);
    let x0 = b.ishr_arith(s0, c24);
    let s1 = b.ishl(xi, c16);
    let x1 = b.ishr_arith(s1, c24);
    let s2 = b.ishl(xi, c8);
    let x2 = b.ishr_arith(s2, c24);
    let x3 = b.ishr_arith(xi, c24);
    [x0, x1, x2, x3]
}

fn portable_dot4_i32_weights(b: &mut ShaderBuilder, weights: [u32; 4], act_u32: u32) -> u32 {
    let [a0, a1, a2, a3] = unpack_packed4_s8_to_i32(b, act_u32);

    let p0 = b.imul(weights[0], a0);
    let p1 = b.imul(weights[1], a1);
    let p2 = b.imul(weights[2], a2);
    let p3 = b.imul(weights[3], a3);
    let p01 = b.iadd(p0, p1);
    let p23 = b.iadd(p2, p3);
    b.iadd(p01, p23)
}

fn portable_dot4_packed4_s8(b: &mut ShaderBuilder, weights_u32: u32, act_u32: u32) -> u32 {
    let weights = unpack_packed4_s8_to_i32(b, weights_u32);
    portable_dot4_i32_weights(b, weights, act_u32)
}

fn pq2_block_int_dot(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    hw_weight_words_base: u32,
    act_buf: u32,
    act_words_base: u32,
    use_sdot: bool,
) -> u32 {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let mut sum = b.const_i32(0);

    for word_j in 0_u32..8 {
        let off = b.const_u32(word_j * 2);
        let hw = b.uadd(hw_weight_words_base, off);
        let pq_word = load_u32_at_hw(b, weights_buf, hw);

        let act_base_off = b.const_u32(word_j * 4);
        let act_idx0 = b.uadd(act_words_base, act_base_off);
        let act_idx1 = b.uadd(act_idx0, c1);
        let act_idx2 = b.uadd(act_idx0, c2);
        let act_idx3 = b.uadd(act_idx0, c3);

        let aw0 = b.load_sb_u32(act_buf, act_idx0);
        let aw1 = b.load_sb_u32(act_buf, act_idx1);
        let aw2 = b.load_sb_u32(act_buf, act_idx2);
        let aw3 = b.load_sb_u32(act_buf, act_idx3);

        let b0 = pq_word;
        let b1 = b.ushr(pq_word, c8);
        let b2 = b.ushr(pq_word, c16);
        let b3 = b.ushr(pq_word, c24);

        for (raw_byte, act_w) in [(b0, aw0), (b1, aw1), (b2, aw2), (b3, aw3)] {
            let dot = if use_sdot {
                let packed = swar_pack_4x2bit_to_4xi8(b, raw_byte);
                b.sdot_packed(packed, act_w)
            } else {
                portable_dot4_from_2bit_byte(b, raw_byte, act_w)
            };
            sum = b.iadd(sum, dot);
        }
    }
    sum
}

/// Emits `#39` `PQ2_0` × `Q8_K` GEMV SPIR-V 1.6 words.
///
/// `fused = false` emits `NoContraction` `fmul` + `fadd` matching CPU `dot_pq2::<false>` bit-for-bit
/// (`0 ULP`). `fused = true` emits `GLSL.std.450` `Fma` (`NoContraction`), whose Vulkan precision
/// inherits `a * b + c` and can differ by `1 ULP` from single-rounded CPU `f32::mul_add` on Adreno
/// drivers lowering to `mad.f32`, requiring a separate numerical profile gate.
///
/// Bindings: `0` read-only `weights` (`u32` words, padded +1 trailing word), `1` read-only
/// packed `Q8KBlock`s (`65` `u32` words per block: `[scale_bits, values[64]]`), `2` writable
/// `output` (`f32`). Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gemv(use_sdot: bool, fused: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c17 = b.const_u32(17);
        let c32 = b.const_u32(32);
        let c65 = b.const_u32(65);
        let mask16 = b.const_u32(0xFFFF);

        let row_blocks = b.umul(row, blocks_per_row);
        let tok_act_base = b.umul(token, act_words_per_token);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_total = b.uadd(row_blocks, blk);
            let hw_base = b.umul(blk_total, c17);
            let scale_raw = load_u32_at_hw(b, weights_buf, hw_base);
            let w_scale_bits = b.uand(scale_raw, mask16);
            let w_scale = b.unpack_half_low(w_scale_bits);

            let q8k_idx = b.ushr(blk, c1);
            let q8k_off = b.umul(q8k_idx, c65);
            let q8k_base = b.uadd(tok_act_base, q8k_off);
            let act_scale_u32 = b.load_sb_u32(act_buf, q8k_base);
            let act_scale = b.bitcast(b.f32_t, act_scale_u32);

            let half = b.uand(blk, c1);
            let half_off = b.umul(half, c32);
            let act_vals_start = b.uadd(q8k_base, c1);
            let act_vals_base = b.uadd(act_vals_start, half_off);

            let hw_words = b.uadd(hw_base, c1);
            let int_dot =
                pq2_block_int_dot(b, weights_buf, hw_words, act_buf, act_vals_base, use_sdot);
            let float_dot = b.i32_to_f32(int_dot);
            let d = b.fmul_nc(w_scale, act_scale);
            let prev = b.load_var_f32(acc_var);
            let next = if fused {
                b.fma(d, float_dot, prev)
            } else {
                let prod = b.fmul_nc(d, float_dot);
                b.fadd_nc(prev, prod)
            };
            b.store_var(acc_var, next);
        });

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let final_acc = b.load_var_f32(acc_var);
        b.store_sb_f32(out_buf, out_idx, final_acc);
    });

    b.finish()
}

/// Emits `#39` `PQ2_0` × `Q8_0` GEMV SPIR-V 1.6 words (supports odd `128`-column multiples).
///
/// Bindings: `0` read-only `weights` (`u32`, +1 pad word), `1` read-only packed `Q8Block`s
/// (`9` `u32` words per 32-element block: `[scale_bits, values[8]]`), `2` writable `output`
/// (`f32`). Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gemv(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c3 = b.const_u32(3);
        let c8 = b.const_u32(8);
        let c16 = b.const_u32(16);
        let c17 = b.const_u32(17);
        let c24 = b.const_u32(24);
        let c48 = b.const_u32(48);
        let mask16 = b.const_u32(0xFFFF);

        let row_blocks = b.umul(row, blocks_per_row);
        let tok_act_base = b.umul(token, act_words_per_token);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_total = b.uadd(row_blocks, blk);
            let hw_base = b.umul(blk_total, c17);
            let scale_raw = load_u32_at_hw(b, weights_buf, hw_base);
            let w_scale_bits = b.uand(scale_raw, mask16);
            let w_scale = b.unpack_half_low(w_scale_bits);
            let hw_words = b.uadd(hw_base, c1);

            let blk_act_off = b.umul(blk, c48);
            let blk_act_base = b.uadd(tok_act_base, blk_act_off);

            let mut block_sum = f_zero;
            for grp in 0_u32..4 {
                let grp_off_c = b.const_u32(grp * 12);
                let grp_base = b.uadd(blk_act_base, grp_off_c);
                let act_scale_u32 = b.load_sb_u32(act_buf, grp_base);
                let act_scale = b.bitcast(b.f32_t, act_scale_u32);

                let mut grp_int = b.const_i32(0);
                for pair_idx in 0_u32..2 {
                    let word_j = grp * 2 + pair_idx;
                    let hw_off = b.const_u32(word_j * 2);
                    let hw = b.uadd(hw_words, hw_off);
                    let pq_word = load_u32_at_hw(b, weights_buf, hw);

                    let act_w_off = b.const_u32(4 + pair_idx * 4);
                    let act_w_start = b.uadd(grp_base, act_w_off);
                    let act_w_i1 = b.uadd(act_w_start, c1);
                    let act_w_i2 = b.uadd(act_w_start, c2);
                    let act_w_i3 = b.uadd(act_w_start, c3);
                    let aw0 = b.load_sb_u32(act_buf, act_w_start);
                    let aw1 = b.load_sb_u32(act_buf, act_w_i1);
                    let aw2 = b.load_sb_u32(act_buf, act_w_i2);
                    let aw3 = b.load_sb_u32(act_buf, act_w_i3);

                    let b0 = pq_word;
                    let b1 = b.ushr(pq_word, c8);
                    let b2 = b.ushr(pq_word, c16);
                    let b3 = b.ushr(pq_word, c24);

                    for (raw_byte, act_w) in [(b0, aw0), (b1, aw1), (b2, aw2), (b3, aw3)] {
                        let dot = if use_sdot {
                            let packed = swar_pack_4x2bit_to_4xi8(b, raw_byte);
                            b.sdot_packed(packed, act_w)
                        } else {
                            portable_dot4_from_2bit_byte(b, raw_byte, act_w)
                        };
                        grp_int = b.iadd(grp_int, dot);
                    }
                }
                let grp_f32 = b.i32_to_f32(grp_int);
                let scaled = b.fmul_nc(act_scale, grp_f32);
                block_sum = b.fadd_nc(block_sum, scaled);
            }

            let prev = b.load_var_f32(acc_var);
            let contrib = b.fmul_nc(w_scale, block_sum);
            let next = b.fadd_nc(prev, contrib);
            b.store_var(acc_var, next);
        });

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let final_acc = b.load_var_f32(acc_var);
        b.store_sb_f32(out_buf, out_idx, final_acc);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Advances a pair of packed ternary state words by one base-3 digit (`4` packed trits) in place."
)]
fn step_ptq1_pair_trits(
    b: &mut ShaderBuilder,
    lo: u32,
    hi: u32,
    c3: u32,
    c8: u32,
    c16: u32,
    c24: u32,
    m00ff: u32,
    mask_trit: u32,
) -> (u32, u32, u32) {
    let wg_lo = b.umul(lo, c3);
    let wg_hi = b.umul(hi, c3);
    let lo_s8 = b.ushr(wg_lo, c8);
    let d0 = b.uand(lo_s8, mask_trit);
    let lo_s24 = b.ushr(wg_lo, c24);
    let d2 = b.uand(lo_s24, mask_trit);
    let hi_s8 = b.ushr(wg_hi, c8);
    let d1 = b.uand(hi_s8, mask_trit);
    let hi_s24 = b.ushr(wg_hi, c24);
    let d3 = b.uand(hi_s24, mask_trit);
    let next_lo = b.uand(wg_lo, m00ff);
    let next_hi = b.uand(wg_hi, m00ff);

    let t1 = b.ushl(d1, c8);
    let t2 = b.ushl(d2, c16);
    let t3 = b.ushl(d3, c24);
    let t01 = b.uor(d0, t1);
    let t23 = b.uor(t2, t3);
    (next_lo, next_hi, b.uor(t01, t23))
}

fn stream_ptq1_block_strided<L, C>(
    b: &mut ShaderBuilder,
    mut load_weight: L,
    wbase: u32,
    word_stride: u32,
    consume_word: C,
) -> u32
where
    L: FnMut(&mut ShaderBuilder, u32) -> u32,
    C: FnMut(&mut ShaderBuilder, usize, u32, u32),
{
    stream_ptq1_block_by_index(
        b,
        |b, word_i| {
            let idx = if word_i == 0 {
                wbase
            } else {
                let off_c = b.const_u32(u32::try_from(word_i).unwrap_or(0) * word_stride);
                b.uadd(wbase, off_c)
            };
            load_weight(b, idx)
        },
        consume_word,
    )
}

fn stream_ptq1_block_by_index<L, C>(
    b: &mut ShaderBuilder,
    mut load_word: L,
    mut consume_word: C,
) -> u32
where
    L: FnMut(&mut ShaderBuilder, usize) -> u32,
    C: FnMut(&mut ShaderBuilder, usize, u32, u32),
{
    let m00ff = b.const_u32(0x00FF_00FF);
    let mask_low_byte = b.const_u32(0xFF);
    let mask_hi_byte = b.const_u32(0xFF00);
    let c3 = b.const_u32(3);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let mask_trit = b.const_u32(3);

    // Load `w6` first for `w_scale` so group `0..=3` can consume streamed trits immediately.
    let w6_head = load_word(b, 6);
    let w_scale_u16 = b.ushr(w6_head, c16);
    let w_scale = b.unpack_half_low(w_scale_u16);

    let mut lo = [0_u32; 4];
    let mut hi = [0_u32; 4];
    for g in 0_usize..4 {
        let wg = load_word(b, g);
        lo[g] = b.uand(wg, m00ff);
        let wg_s8 = b.ushr(wg, c8);
        hi[g] = b.uand(wg_s8, m00ff);
    }
    for n in 0_usize..5 {
        for g in 0_usize..4 {
            let (next_lo, next_hi, packed) =
                step_ptq1_pair_trits(b, lo[g], hi[g], c3, c8, c16, c24, m00ff, mask_trit);
            lo[g] = next_lo;
            hi[g] = next_hi;
            consume_word(b, n * 4 + g, packed, w_scale);
        }
    }

    let mut lo2 = [0_u32; 2];
    let mut hi2 = [0_u32; 2];
    for g2 in 0_usize..2 {
        let wg = load_word(b, 4 + g2);
        lo2[g2] = b.uand(wg, m00ff);
        let wg_s8 = b.ushr(wg, c8);
        hi2[g2] = b.uand(wg_s8, m00ff);
    }
    for n in 0_usize..5 {
        for g2 in 0_usize..2 {
            let (next_lo, next_hi, packed) =
                step_ptq1_pair_trits(b, lo2[g2], hi2[g2], c3, c8, c16, c24, m00ff, mask_trit);
            lo2[g2] = next_lo;
            hi2[g2] = next_hi;
            consume_word(b, 20 + n * 2 + g2, packed, w_scale);
        }
    }

    let b24 = b.uand(w6_head, mask_low_byte);
    let b25_masked = b.uand(w6_head, mask_hi_byte);
    let b25_shifted = b.ushl(b25_masked, c8);
    let mut pair = b.uor(b24, b25_shifted);

    for half_w in 0_usize..2 {
        let mut d_pair = [(0_u32, 0_u32); 2];
        for slot in &mut d_pair {
            pair = b.umul(pair, c3);
            let pair_s8 = b.ushr(pair, c8);
            let ev = b.uand(pair_s8, mask_trit);
            let pair_s24 = b.ushr(pair, c24);
            let od = b.uand(pair_s24, mask_trit);
            pair = b.uand(pair, m00ff);
            *slot = (ev, od);
        }
        let d01 = b.ushl(d_pair[0].1, c8);
        let w_01 = b.uor(d_pair[0].0, d01);
        let d2 = b.ushl(d_pair[1].0, c16);
        let d3 = b.ushl(d_pair[1].1, c24);
        let w_23 = b.uor(d2, d3);
        let word_trits = b.uor(w_01, w_23);
        consume_word(b, 30 + half_w, word_trits, w_scale);
    }

    w_scale
}

#[derive(Clone, Copy)]
struct Ptq1DecodeConsts {
    c3: u32,
    c8: u32,
    c16: u32,
    c24: u32,
    m00ff: u32,
    mask_trit: u32,
}

fn decode_ptq1_pair_word_tail(
    b: &mut ShaderBuilder,
    mut pair: u32,
    consts: Ptq1DecodeConsts,
) -> (u32, [u32; 2]) {
    let mut out = [0_u32; 2];
    for slot in &mut out {
        let mut d_pair = [(0_u32, 0_u32); 2];
        for pair_slot in &mut d_pair {
            pair = b.umul(pair, consts.c3);
            let pair_s8 = b.ushr(pair, consts.c8);
            let ev = b.uand(pair_s8, consts.mask_trit);
            let pair_s24 = b.ushr(pair, consts.c24);
            let od = b.uand(pair_s24, consts.mask_trit);
            pair = b.uand(pair, consts.m00ff);
            *pair_slot = (ev, od);
        }
        let d01 = b.ushl(d_pair[0].1, consts.c8);
        let w_01 = b.uor(d_pair[0].0, d01);
        let d2 = b.ushl(d_pair[1].0, consts.c16);
        let d3 = b.ushl(d_pair[1].1, consts.c24);
        let w_23 = b.uor(d2, d3);
        *slot = b.uor(w_01, w_23);
    }
    (pair, out)
}

fn step_ptq1_packed_state(
    b: &mut ShaderBuilder,
    state: &mut u32,
    repack: bool,
    consts: Ptq1DecodeConsts,
) -> u32 {
    let lo = b.uand(*state, consts.m00ff);
    let s8 = b.ushr(*state, consts.c8);
    let hi = b.uand(s8, consts.m00ff);
    let (next_lo, next_hi, packed) = step_ptq1_pair_trits(
        b,
        lo,
        hi,
        consts.c3,
        consts.c8,
        consts.c16,
        consts.c24,
        consts.m00ff,
        consts.mask_trit,
    );
    if repack {
        let hi_shl = b.ushl(next_hi, consts.c8);
        *state = b.uor(next_lo, hi_shl);
    }
    packed
}

fn stream_ptq1_dual_block_by_index<LG, LU, C>(
    b: &mut ShaderBuilder,
    need_early_scale: bool,
    mut load_gate_word: LG,
    mut load_up_word: LU,
    mut consume_word: C,
) -> (u32, u32)
where
    LG: FnMut(&mut ShaderBuilder, usize) -> u32,
    LU: FnMut(&mut ShaderBuilder, usize) -> u32,
    C: FnMut(&mut ShaderBuilder, usize, u32, u32, u32, u32),
{
    let m00ff = b.const_u32(0x00FF_00FF);
    let mask_low_byte = b.const_u32(0xFF);
    let mask_hi_byte = b.const_u32(0xFF00);
    let c3 = b.const_u32(3);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let mask_trit = b.const_u32(3);
    let consts = Ptq1DecodeConsts {
        c3,
        c8,
        c16,
        c24,
        m00ff,
        mask_trit,
    };

    let extract_scale = |b: &mut ShaderBuilder, head: u32| {
        let scale_u16 = b.ushr(head, c16);
        b.unpack_half_low(scale_u16)
    };
    let mut g_scale = 0_u32;
    let mut u_scale = 0_u32;
    let mut g6_head_cached: Option<u32> = None;
    let mut u6_head_cached: Option<u32> = None;

    let mut g_state = [0_u32; 4];
    let mut u_state = [0_u32; 4];
    for g in 0_usize..4 {
        g_state[g] = load_gate_word(b, g);
        u_state[g] = load_up_word(b, g);
    }
    for n in 0_usize..5 {
        for g in 0_usize..4 {
            let word_idx = n * 4 + g;
            let g_packed = step_ptq1_packed_state(b, &mut g_state[g], n < 4, consts);
            let u_packed = step_ptq1_packed_state(b, &mut u_state[g], n < 4, consts);

            if need_early_scale && word_idx == 7 {
                let g6 = load_gate_word(b, 6);
                let u6 = load_up_word(b, 6);
                g6_head_cached = Some(g6);
                u6_head_cached = Some(u6);
                g_scale = extract_scale(b, g6);
                u_scale = extract_scale(b, u6);
            }
            consume_word(b, word_idx, g_packed, u_packed, g_scale, u_scale);
        }
    }

    let mut g_state2 = [0_u32; 2];
    let mut u_state2 = [0_u32; 2];
    for g2 in 0_usize..2 {
        g_state2[g2] = load_gate_word(b, 4 + g2);
        u_state2[g2] = load_up_word(b, 4 + g2);
    }
    for n in 0_usize..5 {
        for g2 in 0_usize..2 {
            let g_packed = step_ptq1_packed_state(b, &mut g_state2[g2], n < 4, consts);
            let u_packed = step_ptq1_packed_state(b, &mut u_state2[g2], n < 4, consts);
            consume_word(b, 20 + n * 2 + g2, g_packed, u_packed, g_scale, u_scale);
        }
    }

    let g6_head = g6_head_cached.unwrap_or_else(|| load_gate_word(b, 6));
    let u6_head = u6_head_cached.unwrap_or_else(|| load_up_word(b, 6));
    if !need_early_scale {
        g_scale = extract_scale(b, g6_head);
        u_scale = extract_scale(b, u6_head);
    }

    let g_b24 = b.uand(g6_head, mask_low_byte);
    let g_b25_masked = b.uand(g6_head, mask_hi_byte);
    let g_b25_shifted = b.ushl(g_b25_masked, c8);
    let g_pair = b.uor(g_b24, g_b25_shifted);
    let (_, g_tail_words) = decode_ptq1_pair_word_tail(b, g_pair, consts);

    let u_b24 = b.uand(u6_head, mask_low_byte);
    let u_b25_masked = b.uand(u6_head, mask_hi_byte);
    let u_b25_shifted = b.ushl(u_b25_masked, c8);
    let u_pair = b.uor(u_b24, u_b25_shifted);
    let (_, u_tail_words) = decode_ptq1_pair_word_tail(b, u_pair, consts);

    for half_w in 0_usize..2 {
        consume_word(
            b,
            30 + half_w,
            g_tail_words[half_w],
            u_tail_words[half_w],
            g_scale,
            u_scale,
        );
    }

    (g_scale, u_scale)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unifies streaming PTQ1_0 x Q8_0 dot product across K tokens (1-tok GEMV, 4-tok GEMM, and 16-tok/32-tok shared-memory GEMM)."
)]
fn emit_ptq1_q8_0_stream_block<const K: usize, LW, LA>(
    b: &mut ShaderBuilder,
    load_weight: LW,
    load_act: LA,
    wbase: u32,
    word_stride: u32,
    blk_act_bases: [u32; K],
    use_sdot: bool,
    pinned_4lane: bool,
    lane_vars: &[[u32; 4]; K],
) where
    LW: FnMut(&mut ShaderBuilder, u32) -> u32,
    LA: FnMut(&mut ShaderBuilder, u32) -> u32,
{
    let f_zero = b.const_f32(0.0);
    let i_zero = b.const_i32(0);
    let mut load_act = load_act;
    let mut act_scales = [f_zero; K];
    let mut block_sums = [f_zero; K];
    let mut lane_sums = [[i_zero; 4]; K];
    let mut isums = [i_zero; K];

    let w_scale = stream_ptq1_block_strided(
        b,
        load_weight,
        wbase,
        word_stride,
        |b, word_idx, packed_trits, w_scale| {
            let grp = u32::try_from(word_idx / 8).unwrap_or(0);
            let in_grp = u32::try_from(word_idx % 8).unwrap_or(0);
            let grp_off_c = b.const_u32(grp * 12);
            if in_grp == 0 {
                for (k, &base) in blk_act_bases.iter().enumerate() {
                    let sb_idx = b.uadd(base, grp_off_c);
                    let u = load_act(b, sb_idx);
                    act_scales[k] = b.bitcast(b.f32_t, u);
                }
                if pinned_4lane {
                    lane_sums = [[i_zero; 4]; K];
                } else {
                    isums = [i_zero; K];
                }
            }

            let act_w_off = b.const_u32(grp * 12 + 4 + in_grp);
            let lane_idx = word_idx % 4;
            if K == 1 {
                let act_w_idx = b.uadd(blk_act_bases[0], act_w_off);
                let aw = load_act(b, act_w_idx);
                let dot = dot_trit_lanes_with_act(b, packed_trits, aw, use_sdot);
                if pinned_4lane {
                    lane_sums[0][lane_idx] = b.iadd(lane_sums[0][lane_idx], dot);
                } else {
                    isums[0] = b.iadd(isums[0], dot);
                }
            } else if use_sdot {
                let packed_w = swar_bias_minus_one(b, packed_trits);
                for (k, &base) in blk_act_bases.iter().enumerate() {
                    let act_w_idx = b.uadd(base, act_w_off);
                    let aw = load_act(b, act_w_idx);
                    let dot = b.sdot_packed(packed_w, aw);
                    if pinned_4lane {
                        lane_sums[k][lane_idx] = b.iadd(lane_sums[k][lane_idx], dot);
                    } else {
                        isums[k] = b.iadd(isums[k], dot);
                    }
                }
            } else {
                let w_i32 = unpack_packed_trits_to_i32_weights(b, packed_trits);
                for (k, &base) in blk_act_bases.iter().enumerate() {
                    let act_w_idx = b.uadd(base, act_w_off);
                    let aw = load_act(b, act_w_idx);
                    let dot = portable_dot4_i32_weights(b, w_i32, aw);
                    if pinned_4lane {
                        lane_sums[k][lane_idx] = b.iadd(lane_sums[k][lane_idx], dot);
                    } else {
                        isums[k] = b.iadd(isums[k], dot);
                    }
                }
            }

            if in_grp == 7 {
                for k in 0..K {
                    if pinned_4lane {
                        let d = b.fmul_nc(w_scale, act_scales[k]);
                        for (&lane_var, &sum_val) in lane_vars[k].iter().zip(&lane_sums[k]) {
                            let lane_f32 = b.i32_to_f32(sum_val);
                            let prev = b.load_var_f32(lane_var);
                            let next = b.fma(lane_f32, d, prev);
                            b.store_var(lane_var, next);
                        }
                    } else {
                        let grp_sum_f32 = b.i32_to_f32(isums[k]);
                        let scaled = b.fmul_nc(act_scales[k], grp_sum_f32);
                        block_sums[k] = b.fadd_nc(block_sums[k], scaled);
                    }
                }
            }
        },
    );

    if !pinned_4lane {
        for (row_vars, &block_sum) in lane_vars.iter().zip(&block_sums) {
            let prev = b.load_var_f32(row_vars[0]);
            let contrib = b.fmul_nc(w_scale, block_sum);
            let next = b.fadd_nc(prev, contrib);
            b.store_var(row_vars[0], next);
        }
    }
}

fn dot_trit_lanes_with_act(b: &mut ShaderBuilder, lanes: u32, act_w: u32, use_sdot: bool) -> u32 {
    if use_sdot {
        let packed_w = swar_bias_minus_one(b, lanes);
        b.sdot_packed(packed_w, act_w)
    } else {
        portable_dot4_from_packed_trits(b, lanes, act_w)
    }
}

/// Emits `#39` `PTQ1_0` × `Q8_0` GEMV SPIR-V 1.6 words (`pinned_4lane` or standard).
///
/// Bindings: `0` read-only `weights` (`7` `u32` words per 128-element `PTQ1_0` block),
/// `1` read-only packed `Q8Block`s (`9` `u32` words per 32-element block), `2` writable `output`
/// (`f32`). Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8_0_gemv(use_sdot: bool, pinned_4lane: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let lane_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for var in lane_vars {
            b.store_var(var, f_zero);
        }

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c7 = b.const_u32(7);
        let c48 = b.const_u32(48);

        let row_blocks = b.umul(row, blocks_per_row);
        let tok_act_base = b.umul(token, act_words_per_token);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_total = b.uadd(row_blocks, blk);
            let wbase = b.umul(blk_total, c7);
            let blk_act_off = b.umul(blk, c48);
            let blk_act_base = b.uadd(tok_act_base, blk_act_off);

            emit_ptq1_q8_0_stream_block(
                b,
                |b, idx| b.load_sb_u32(weights_buf, idx),
                |b, idx| b.load_sb_u32(act_buf, idx),
                wbase,
                1,
                [blk_act_base],
                use_sdot,
                pinned_4lane,
                &[lane_vars],
            );
        });

        let final_val = if pinned_4lane {
            let l0 = b.load_var_f32(lane_vars[0]);
            let l1 = b.load_var_f32(lane_vars[1]);
            let l2 = b.load_var_f32(lane_vars[2]);
            let l3 = b.load_var_f32(lane_vars[3]);
            let s01 = b.fadd_nc(l0, l1);
            let s23 = b.fadd_nc(l2, l3);
            b.fadd_nc(s01, s23)
        } else {
            b.load_var_f32(lane_vars[0])
        };
        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        b.store_sb_f32(out_buf, out_idx, final_val);
    });

    b.finish()
}

/// Emits `#39` `PTQ1_0` × `Q8_K` direct GEMV SPIR-V 1.6 words (supports odd `128`-col multiples).
///
/// Bindings: `0` read-only `PTQ1_0` weights (`7` `u32`/block), `1` read-only `Q8KBlock` (`65`
/// `u32`/block), `2` writable `output` (`f32`).
#[must_use]
pub fn ptq1_q8k_gemv(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c7 = b.const_u32(7);
        let c32 = b.const_u32(32);
        let c65 = b.const_u32(65);

        let row_blocks = b.umul(row, blocks_per_row);
        let tok_act_base = b.umul(token, act_words_per_token);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_total = b.uadd(row_blocks, blk);
            let wbase = b.umul(blk_total, c7);

            let q8k_idx = b.ushr(blk, c1);
            let q8k_off = b.umul(q8k_idx, c65);
            let q8k_base = b.uadd(tok_act_base, q8k_off);
            let act_scale_u32 = b.load_sb_u32(act_buf, q8k_base);
            let act_scale = b.bitcast(b.f32_t, act_scale_u32);

            let half = b.uand(blk, c1);
            let half_off = b.umul(half, c32);
            let q8k_vals_start = b.uadd(q8k_base, c1);
            let act_vals_base = b.uadd(q8k_vals_start, half_off);

            let mut sum_int = b.const_i32(0);
            let w_scale = stream_ptq1_block_strided(
                b,
                |b, idx| b.load_sb_u32(weights_buf, idx),
                wbase,
                1,
                |b, word_idx, lanes, _| {
                    let off_c = b.const_u32(u32::try_from(word_idx).unwrap_or(0));
                    let act_idx = b.uadd(act_vals_base, off_c);
                    let act_w = b.load_sb_u32(act_buf, act_idx);
                    let dot = dot_trit_lanes_with_act(b, lanes, act_w, use_sdot);
                    sum_int = b.iadd(sum_int, dot);
                },
            );

            let sum_f32 = b.i32_to_f32(sum_int);
            let d = b.fmul_nc(w_scale, act_scale);
            let prev = b.load_var_f32(acc_var);
            let prod = b.fmul_nc(d, sum_f32);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc_var, next);
        });

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let final_acc = b.load_var_f32(acc_var);
        b.store_sb_f32(out_buf, out_idx, final_acc);
    });

    b.finish()
}

fn attn_valid_len(
    b: &mut ShaderBuilder,
    qi: u32,
    past_len: u32,
    total_seq: u32,
    causal: u32,
) -> u32 {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let is_causal = b.u_ne(causal, c0);
    let past_q = b.uadd(past_len, qi);
    let past_q1 = b.uadd(past_q, c1);
    let exceeds = b.u_lt(total_seq, past_q1);
    let clamped = b.select(b.u32_t, exceeds, total_seq, past_q1);
    b.select(b.u32_t, is_causal, clamped, total_seq)
}

fn portable_dot4_u8_packed4_s8(b: &mut ShaderBuilder, u4: u32, act_s4: u32) -> u32 {
    let m_ff = b.const_u32(0xFF);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let u0 = b.uand(u4, m_ff);
    let u1s = b.ushr(u4, c8);
    let u1 = b.uand(u1s, m_ff);
    let u2s = b.ushr(u4, c16);
    let u2 = b.uand(u2s, m_ff);
    let u3 = b.ushr(u4, c24);
    let weights = [
        b.bitcast(b.i32_t, u0),
        b.bitcast(b.i32_t, u1),
        b.bitcast(b.i32_t, u2),
        b.bitcast(b.i32_t, u3),
    ];
    portable_dot4_i32_weights(b, weights, act_s4)
}

fn coalesced_pq2_scale(b: &mut ShaderBuilder, weights_buf: u32, tile_base: u32, lane: u32) -> u32 {
    coalesced_pq2_scale_from_loader(b, |b, idx| b.load_sb_u32(weights_buf, idx), tile_base, lane)
}

fn coalesced_pq2_scale_from_loader<L>(
    b: &mut ShaderBuilder,
    mut load_word: L,
    base: u32,
    lane: u32,
) -> u32
where
    L: FnMut(&mut ShaderBuilder, u32) -> u32,
{
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let pair_off = b.ushr(lane, c1);
    let idx = b.uadd(base, pair_off);
    let raw_pair = load_word(b, idx);
    let (s_ev, s_od) = b.unpack_half_pair(raw_pair);
    let odd_bit = b.uand(lane, c1);
    let is_odd = b.u_ne(odd_bit, c0);
    b.select(b.f32_t, is_odd, s_od, s_ev)
}

fn coalesced_pq2_unpack_4digits(b: &mut ShaderBuilder, pq_word: u32) -> [u32; 4] {
    let m03 = b.const_u32(0x0303_0303);
    let c2 = b.const_u32(2);
    let c4 = b.const_u32(4);
    let c6 = b.const_u32(6);
    let q0 = b.uand(pq_word, m03);
    let s2 = b.ushr(pq_word, c2);
    let q1 = b.uand(s2, m03);
    let s4 = b.ushr(pq_word, c4);
    let q2 = b.uand(s4, m03);
    let s6 = b.ushr(pq_word, c6);
    let q3 = b.uand(s6, m03);
    [q0, q1, q2, q3]
}

fn dot_pq2_4digits_acc_words(
    b: &mut ShaderBuilder,
    q: [u32; 4],
    plane_words: [u32; 4],
    init_sum: u32,
    use_sdot: bool,
) -> u32 {
    // A block has 128 products bounded by 3 * 128, so every partial sum
    // fits in i32. Form independent plane pairs before consuming the prior
    // word. This cuts 32 dependent adds to 10 without reordering any float.
    let dots: [u32; 4] = std::array::from_fn(|i| {
        if use_sdot {
            b.sdot_packed(q[i], plane_words[i])
        } else {
            portable_dot4_u8_packed4_s8(b, q[i], plane_words[i])
        }
    });
    let low = b.iadd(dots[0], dots[1]);
    let high = b.iadd(dots[2], dots[3]);
    let word = b.iadd(low, high);
    b.iadd(init_sum, word)
}

fn dot_pq2_4digits_acc_vec(
    b: &mut ShaderBuilder,
    q: [u32; 4],
    plane_vec: u32,
    init_sum: u32,
    use_sdot: bool,
) -> u32 {
    let planes = [0, 1, 2, 3].map(|i| b.composite_extract(b.u32_t, plane_vec, i));
    dot_pq2_4digits_acc_words(b, q, planes, init_sum, use_sdot)
}

fn dot_pq2_4digits_acc_from_loader<L>(
    b: &mut ShaderBuilder,
    q: [u32; 4],
    mut load_word: L,
    act_words_base: u32,
    init_sum: u32,
    use_sdot: bool,
) -> u32
where
    L: FnMut(&mut ShaderBuilder, u32) -> u32,
{
    let plane_words = std::array::from_fn(|digit| {
        let d_off = b.const_u32(u32::try_from(digit).unwrap_or(0));
        let act_idx = b.uadd(act_words_base, d_off);
        load_word(b, act_idx)
    });
    dot_pq2_4digits_acc_words(b, q, plane_words, init_sum, use_sdot)
}

fn store_maybe_residual_f32(
    b: &mut ShaderBuilder,
    out_buf: u32,
    res_buf: Option<u32>,
    out_idx: u32,
    final_acc: u32,
) {
    let out_val = res_buf.map_or(final_acc, |res_var| {
        let r_val = b.load_sb_f32(res_var, out_idx);
        b.fadd_nc(final_acc, r_val)
    });
    b.store_sb_f32(out_buf, out_idx, out_val);
}

fn clamp_four_token_act_bases(
    b: &mut ShaderBuilder,
    tok_base: u32,
    tokens: u32,
    act_words_per_token: u32,
) -> ([u32; 4], [u32; 4]) {
    let c1 = b.const_u32(1);
    let last_tok = b.usub(tokens, c1);
    let mut tok_clamped = [0_u32; 4];
    let mut tok_act_bases = [0_u32; 4];
    for k in 0_u32..4 {
        let k_c = b.const_u32(k);
        let tk = b.uadd(tok_base, k_c);
        let is_valid = b.u_lt(tk, tokens);
        let clamped = b.select(b.u32_t, is_valid, tk, last_tok);
        let ki = usize::try_from(k).unwrap_or(0);
        tok_clamped[ki] = tk;
        tok_act_bases[ki] = b.umul(clamped, act_words_per_token);
    }
    (tok_clamped, tok_act_bases)
}

struct Coalesced544LaneCoords {
    scale_vec_off: u32,
    scale_comp: u32,
    is_odd: u32,
    w0_off: u32,
    w1_off: u32,
}

fn coalesced_544_lane_coords(b: &mut ShaderBuilder, lane: u32) -> Coalesced544LaneCoords {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c3 = b.const_u32(3);
    let c8 = b.const_u32(8);
    let c72 = b.const_u32(72);
    let pair = b.ushr(lane, c1);
    let scale_vec_off = b.ushr(lane, c3);
    let scale_comp = b.uand(pair, c3);
    let odd_bit = b.uand(lane, c1);
    let is_odd = b.u_ne(odd_bit, c0);
    let w0_off = b.uadd(c8, lane);
    let w1_off = b.uadd(c72, lane);
    Coalesced544LaneCoords {
        scale_vec_off,
        scale_comp,
        is_odd,
        w0_off,
        w1_off,
    }
}

fn load_coalesced_544_scale_and_vecs(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    tile_vec_base: u32,
    coords: &Coalesced544LaneCoords,
) -> (u32, u32, u32) {
    let scale_idx = b.uadd(tile_vec_base, coords.scale_vec_off);
    let scale_vec = b.load_sb_uvec4(weights_buf, scale_idx);
    let w0_idx = b.uadd(tile_vec_base, coords.w0_off);
    let w_vec0 = b.load_sb_uvec4(weights_buf, w0_idx);
    let w1_idx = b.uadd(tile_vec_base, coords.w1_off);
    let w_vec1 = b.load_sb_uvec4(weights_buf, w1_idx);

    let s_words = [
        b.composite_extract(b.u32_t, scale_vec, 0),
        b.composite_extract(b.u32_t, scale_vec, 1),
        b.composite_extract(b.u32_t, scale_vec, 2),
        b.composite_extract(b.u32_t, scale_vec, 3),
    ];
    let raw_pair = select_four_u32(b, coords.scale_comp, s_words);
    let (s_ev, s_od) = b.unpack_half_pair(raw_pair);
    let w_scale = b.select(b.f32_t, coords.is_odd, s_od, s_ev);
    (w_scale, w_vec0, w_vec1)
}

fn emit_2x_k_loop<T, L, E>(
    b: &mut ShaderBuilder,
    start: u32,
    limit: u32,
    step: u32,
    mut load_blk: L,
    mut eval_blk: E,
) where
    L: FnMut(&mut ShaderBuilder, u32) -> T,
    E: FnMut(&mut ShaderBuilder, T),
{
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    if step == 1 {
        let tail = b.uand(limit, c1);
        let even_blocks = b.usub(limit, tail);
        b.emit_for_range(start, even_blocks, c2, |b, blk| {
            let blk1 = b.uadd(blk, c1);
            let in0 = load_blk(b, blk);
            let in1 = load_blk(b, blk1);
            eval_blk(b, in0);
            eval_blk(b, in1);
        });
        let has_tail = b.u_ne(tail, c0);
        b.emit_if(has_tail, |b| {
            let in_tail = load_blk(b, even_blocks);
            eval_blk(b, in_tail);
        });
    } else {
        let c3 = b.const_u32(3);
        let c4 = b.const_u32(4);
        let c8 = b.const_u32(8);
        let has_work = b.u_lt(start, limit);
        let diff = b.usub(limit, start);
        let rem = b.select(b.u32_t, has_work, diff, c0);
        let rem_round = b.uadd(rem, c3);
        let iters = b.ushr(rem_round, c2);
        let pairs = b.ushr(iters, c1);
        let pair_span = b.ushl(pairs, c3);
        let pair_end = b.uadd(start, pair_span);
        b.emit_for_range(start, pair_end, c8, |b, blk| {
            let blk1 = b.uadd(blk, c4);
            let in0 = load_blk(b, blk);
            let in1 = load_blk(b, blk1);
            eval_blk(b, in0);
            eval_blk(b, in1);
        });
        let tail_bit = b.uand(iters, c1);
        let has_tail = b.u_ne(tail_bit, c0);
        b.emit_if(has_tail, |b| {
            let in_tail = load_blk(b, pair_end);
            eval_blk(b, in_tail);
        });
    }
}

#[derive(Clone, Copy)]
struct Pq2WeightBlock {
    blk: u32,
    w_scale: u32,
    w_vec0: u32,
    w_vec1: u32,
}

fn load_pq2_weight_block(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    rg_vec_base: u32,
    coords: &Coalesced544LaneCoords,
    blk: u32,
) -> Pq2WeightBlock {
    let c136 = b.const_u32(136);
    let tile_vec_off = b.umul(blk, c136);
    let tile_vec_base = b.uadd(rg_vec_base, tile_vec_off);
    let (w_scale, w_vec0, w_vec1) =
        load_coalesced_544_scale_and_vecs(b, weights_buf, tile_vec_base, coords);
    Pq2WeightBlock {
        blk,
        w_scale,
        w_vec0,
        w_vec1,
    }
}

#[derive(Clone, Copy)]
struct Pq2DualWeightBlock {
    gate: Pq2WeightBlock,
    up: Pq2WeightBlock,
}

fn load_pq2_dual_weight_block(
    b: &mut ShaderBuilder,
    gate_buf: u32,
    up_buf: u32,
    rg_vec_base: u32,
    coords: &Coalesced544LaneCoords,
    blk: u32,
) -> Pq2DualWeightBlock {
    let c136 = b.const_u32(136);
    let tile_vec_off = b.umul(blk, c136);
    let tile_vec_base = b.uadd(rg_vec_base, tile_vec_off);
    let (g_scale, g_vec0, g_vec1) =
        load_coalesced_544_scale_and_vecs(b, gate_buf, tile_vec_base, coords);
    let (u_scale, u_vec0, u_vec1) =
        load_coalesced_544_scale_and_vecs(b, up_buf, tile_vec_base, coords);
    Pq2DualWeightBlock {
        gate: Pq2WeightBlock {
            blk,
            w_scale: g_scale,
            w_vec0: g_vec0,
            w_vec1: g_vec1,
        },
        up: Pq2WeightBlock {
            blk,
            w_scale: u_scale,
            w_vec0: u_vec0,
            w_vec1: u_vec1,
        },
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates 1 or 2 (gate/up) PQ2_0 × Q8K blocks in lockstep loading each uniform act uvec4 once on demand."
)]
fn eval_pq2_q8k_uvec4_blocks<const N: usize>(
    b: &mut ShaderBuilder,
    act_buf: u32,
    tok_act_vec_base: u32,
    blk: u32,
    weights: [Pq2WeightBlock; N],
    acc_vars: [u32; N],
    use_sdot: bool,
    fused: bool,
) {
    let c9 = b.const_u32(9);
    let act_vec_off = b.umul(blk, c9);
    let act_blk_vec_base = b.uadd(tok_act_vec_base, act_vec_off);

    let mut int_sums = [b.const_i32(0); N];
    for word_j in 0_usize..8 {
        let plane_vec_off = b.const_u32(1 + u32::try_from(word_j).unwrap_or(0));
        let plane_vec_idx = b.uadd(act_blk_vec_base, plane_vec_off);
        let plane_vec = b.load_sb_uvec4(act_buf, plane_vec_idx);
        let plane_words: [u32; 4] = std::array::from_fn(|digit| {
            b.composite_extract(b.u32_t, plane_vec, u32::try_from(digit).unwrap_or(0))
        });

        let w_comp = u32::try_from(word_j % 4).unwrap_or(0);
        for (k, w) in weights.iter().enumerate() {
            let w_vec = if word_j < 4 { w.w_vec0 } else { w.w_vec1 };
            let pq_word = b.composite_extract(b.u32_t, w_vec, w_comp);
            let q = coalesced_pq2_unpack_4digits(b, pq_word);
            int_sums[k] = dot_pq2_4digits_acc_words(b, q, plane_words, int_sums[k], use_sdot);
        }
    }

    let hdr_vec = b.load_sb_uvec4(act_buf, act_blk_vec_base);
    let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
    let act_scale = b.bitcast(b.f32_t, act_scale_u32);
    let hsum_u32 = b.composite_extract(b.u32_t, hdr_vec, 1);
    let half_sum = b.bitcast(b.i32_t, hsum_u32);

    for ((&int_sum, w), &acc_var) in int_sums.iter().zip(&weights).zip(&acc_vars) {
        let corrected = b.isub(int_sum, half_sum);
        let float_dot = b.i32_to_f32(corrected);
        let d = b.fmul_nc(w.w_scale, act_scale);
        let prev = b.load_var_f32(acc_var);
        let next = if fused {
            b.fma(d, float_dot, prev)
        } else {
            let prod = b.fmul_nc(d, float_dot);
            b.fadd_nc(prev, prod)
        };
        b.store_var(acc_var, next);
    }
}

/// Emits coalesced 64-row `PQ2_0` × 4-plane `Q8_K` GEMV SPIR-V 1.6 words (`0%` weight overhead).
///
/// Bindings: `0` read-only coalesced `weights` (`136` `uvec4`s / `544` `u32`s per `(row_group_64, k_block_128)`),
/// `1` read-only 4-plane `Q8_K` (`36` `u32` words / `9` `uvec4`s per 128 elements: `[scale_bits, half_sum_i32, pad0, pad1, 32 plane words]`),
/// `2` writable `output` (`f32`), optional `3` read-only `residual` (`f32`).
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gemv_coalesced(use_sdot: bool, fused: bool, has_residual: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let res_buf = has_residual.then(|| b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly));

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let c136 = b.const_u32(136);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_base = b.umul(token, act_vecs_per_token);

        emit_2x_k_loop(
            b,
            c0,
            blocks_per_row,
            1,
            |b, blk| load_pq2_weight_block(b, weights_buf, rg_vec_base, &coords, blk),
            |b, w| {
                eval_pq2_q8k_uvec4_blocks(
                    b,
                    act_buf,
                    tok_act_vec_base,
                    w.blk,
                    [w],
                    [acc_var],
                    use_sdot,
                    fused,
                );
            },
        );

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let final_acc = b.load_var_f32(acc_var);
        store_maybe_residual_f32(b, out_buf, res_buf, out_idx, final_acc);
    });

    b.finish()
}

/// Emits coalesced 64-row Ã— 4-token `PQ2_0` Ã— 4-plane `Q8_K` GEMM SPIR-V 1.6 words.
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(4), 1)`. Each weight word is loaded and
/// unpacked once per K-block and reused across up to 4 consecutive tokens cleanly.
/// Push constants (`4 Ã— u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gemm_4tok_coalesced(use_sdot: bool, fused: bool, has_residual: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let res_buf = has_residual.then(|| b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly));

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c6 = b.const_u32(6);
        let c36 = b.const_u32(36);
        let c63 = b.const_u32(63);
        let c544 = b.const_u32(544);

        let (tok_clamped, tok_act_bases) =
            clamp_four_token_act_bases(b, tok_base, tokens, act_words_per_token);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let lane4 = b.umul(lane, c4);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c544);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_off = b.umul(blk, c544);
            let tile_base = b.uadd(rg_base, blk_off);
            let w_scale = coalesced_pq2_scale(b, weights_buf, tile_base, lane);
            let act_off = b.umul(blk, c36);
            let act_bases = tok_act_bases.map(|base| b.uadd(base, act_off));
            let mut int_sums = [b.const_i32(0); 4];

            for word_j in 0_u32..8 {
                let w_off = b.const_u32(32 + (word_j / 4) * 256 + (word_j % 4));
                let w_lane_off = b.uadd(w_off, lane4);
                let w_idx = b.uadd(tile_base, w_lane_off);
                let pq_word = b.load_sb_u32(weights_buf, w_idx);
                let q = coalesced_pq2_unpack_4digits(b, pq_word);
                let plane_off = b.const_u32(4 + word_j * 4);
                for (t_idx, &a_base) in act_bases.iter().enumerate() {
                    let plane_base = b.uadd(a_base, plane_off);
                    int_sums[t_idx] = dot_pq2_4digits_acc_from_loader(
                        b,
                        q,
                        |b, idx| b.load_sb_u32(act_buf, idx),
                        plane_base,
                        int_sums[t_idx],
                        use_sdot,
                    );
                }
            }

            for ((&a_base, &int_sum), &acc_var) in act_bases.iter().zip(&int_sums).zip(&acc_vars) {
                let act_scale_u32 = b.load_sb_u32(act_buf, a_base);
                let act_scale = b.bitcast(b.f32_t, act_scale_u32);
                let hsum_idx = b.uadd(a_base, c1);
                let hsum_u32 = b.load_sb_u32(act_buf, hsum_idx);
                let half_sum = b.bitcast(b.i32_t, hsum_u32);
                let corrected = b.isub(int_sum, half_sum);
                let float_dot = b.i32_to_f32(corrected);
                let d = b.fmul_nc(w_scale, act_scale);
                let prev = b.load_var_f32(acc_var);
                let next = if fused {
                    b.fma(d, float_dot, prev)
                } else {
                    let prod = b.fmul_nc(d, float_dot);
                    b.fadd_nc(prev, prod)
                };
                b.store_var(acc_var, next);
            }
        });

        for (&tk, &acc_var) in tok_clamped.iter().zip(&acc_vars) {
            let valid = b.u_lt(tk, tokens);
            b.emit_if(valid, |b| {
                let tok_out = b.umul(tk, rows);
                let out_idx = b.uadd(tok_out, row);
                let final_acc = b.load_var_f32(acc_var);
                store_maybe_residual_f32(b, out_buf, res_buf, out_idx, final_acc);
            });
        }
    });

    b.finish()
}

fn eval_pq2_q8_0_uvec4_blocks<const N: usize>(
    b: &mut ShaderBuilder,
    act_buf: u32,
    tok_act_vec_base: u32,
    blk: u32,
    weights: [Pq2WeightBlock; N],
    acc_vars: [u32; N],
    use_sdot: bool,
) {
    let f_zero = b.const_f32(0.0);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let c12 = b.const_u32(12);
    let blk_act_vec_off = b.umul(blk, c12);
    let blk_act_vec_base = b.uadd(tok_act_vec_base, blk_act_vec_off);
    let mut block_sums = [f_zero; N];

    for grp in 0_u32..4 {
        let grp_vec_base = if grp == 0 {
            blk_act_vec_base
        } else {
            let grp_vec_off = b.const_u32(grp * 3);
            b.uadd(blk_act_vec_base, grp_vec_off)
        };
        let mut grp_ints = [b.const_i32(0); N];

        for pair_idx in 0_u32..2 {
            let aw_vec_off = b.const_u32(1 + pair_idx);
            let aw_vec_idx = b.uadd(grp_vec_base, aw_vec_off);
            let aw_vec = b.load_sb_uvec4(act_buf, aw_vec_idx);
            let act_words: [u32; 4] = std::array::from_fn(|comp| {
                b.composite_extract(b.u32_t, aw_vec, u32::try_from(comp).unwrap_or(0))
            });

            let word_j = usize::try_from(grp * 2 + pair_idx).unwrap_or(0);
            let w_comp = u32::try_from(word_j % 4).unwrap_or(0);
            for (k, w) in weights.iter().enumerate() {
                let w_vec = if word_j < 4 { w.w_vec0 } else { w.w_vec1 };
                let pq_word = b.composite_extract(b.u32_t, w_vec, w_comp);
                let b0 = pq_word;
                let b1 = b.ushr(pq_word, c8);
                let b2 = b.ushr(pq_word, c16);
                let b3 = b.ushr(pq_word, c24);
                for (raw_byte, act_w) in [b0, b1, b2, b3].into_iter().zip(act_words) {
                    let dot = if use_sdot {
                        let packed = swar_pack_4x2bit_to_4xi8(b, raw_byte);
                        b.sdot_packed(packed, act_w)
                    } else {
                        portable_dot4_from_2bit_byte(b, raw_byte, act_w)
                    };
                    grp_ints[k] = b.iadd(grp_ints[k], dot);
                }
            }
        }

        let hdr_vec = b.load_sb_uvec4(act_buf, grp_vec_base);
        let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
        let act_scale = b.bitcast(b.f32_t, act_scale_u32);
        for (block_sum, &grp_int) in block_sums.iter_mut().zip(&grp_ints) {
            let grp_f32 = b.i32_to_f32(grp_int);
            let scaled = b.fmul_nc(act_scale, grp_f32);
            *block_sum = b.fadd_nc(*block_sum, scaled);
        }
    }

    for ((&block_sum, w), &acc_var) in block_sums.iter().zip(&weights).zip(&acc_vars) {
        let prev = b.load_var_f32(acc_var);
        let contrib = b.fmul_nc(w.w_scale, block_sum);
        let next = b.fadd_nc(prev, contrib);
        b.store_var(acc_var, next);
    }
}

/// Emits coalesced 64-row `PQ2_0` × `Q8_0` GEMV SPIR-V 1.6 words (odd `128`-col support).
///
/// Bindings: `0` read-only coalesced `PQ2` weights (`136` `uvec4`s / `544` `u32`s per block-tile), `1` read-only
/// `Q8Block` (`12` `u32` / `3` `uvec4` per 32-elem block), `2` writable `output` (`f32`).
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gemv_coalesced(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let c136 = b.const_u32(136);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_base = b.umul(token, act_vecs_per_token);

        emit_2x_k_loop(
            b,
            c0,
            blocks_per_row,
            1,
            |b, blk| load_pq2_weight_block(b, weights_buf, rg_vec_base, &coords, blk),
            |b, w| {
                eval_pq2_q8_0_uvec4_blocks(
                    b,
                    act_buf,
                    tok_act_vec_base,
                    w.blk,
                    [w],
                    [acc_var],
                    use_sdot,
                );
            },
        );

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let final_acc = b.load_var_f32(acc_var);
        b.store_sb_f32(out_buf, out_idx, final_acc);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Maintains clean SPIR-V emission decomposition for 4-token PQ2xQ8_0 groups."
)]
fn pq2_q8_0_4tok_group_step(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    tile_base: u32,
    lane4: u32,
    act_buf: u32,
    blk_act_bases: [u32; 4],
    grp: u32,
    use_sdot: bool,
    block_sums: &mut [u32; 4],
) {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let grp_off_c = b.const_u32(grp * 12);
    let grp_bases = blk_act_bases.map(|base| b.uadd(base, grp_off_c));
    let act_scales = grp_bases.map(|gb| {
        let u = b.load_sb_u32(act_buf, gb);
        b.bitcast(b.f32_t, u)
    });
    let mut grp_ints = [b.const_i32(0); 4];

    for pair_idx in 0_u32..2 {
        let word_j = grp * 2 + pair_idx;
        let half_j = word_j / 4;
        let comp = word_j % 4;
        let w_off = b.const_u32(32 + half_j * 256 + comp);
        let w_lane_off = b.uadd(w_off, lane4);
        let w_idx = b.uadd(tile_base, w_lane_off);
        let pq_word = b.load_sb_u32(weights_buf, w_idx);
        let raw_bytes = [
            pq_word,
            b.ushr(pq_word, c8),
            b.ushr(pq_word, c16),
            b.ushr(pq_word, c24),
        ];
        let act_w_off = b.const_u32(4 + pair_idx * 4);
        if use_sdot {
            let packed_bytes = raw_bytes.map(|rb| swar_pack_4x2bit_to_4xi8(b, rb));
            for (k, &gb) in grp_bases.iter().enumerate() {
                let a0 = b.uadd(gb, act_w_off);
                let a1 = b.uadd(a0, c1);
                let a2 = b.uadd(a0, c2);
                let a3 = b.uadd(a0, c3);
                for (pb, ai) in packed_bytes.iter().zip([a0, a1, a2, a3]) {
                    let aw = b.load_sb_u32(act_buf, ai);
                    let dot = b.sdot_packed(*pb, aw);
                    grp_ints[k] = b.iadd(grp_ints[k], dot);
                }
            }
        } else {
            let unpacked = raw_bytes.map(|rb| unpack_2bit_byte_to_i32_weights(b, rb));
            for (k, &gb) in grp_bases.iter().enumerate() {
                let a0 = b.uadd(gb, act_w_off);
                let a1 = b.uadd(a0, c1);
                let a2 = b.uadd(a0, c2);
                let a3 = b.uadd(a0, c3);
                for (ws, ai) in unpacked.iter().zip([a0, a1, a2, a3]) {
                    let aw = b.load_sb_u32(act_buf, ai);
                    let dot = portable_dot4_i32_weights(b, *ws, aw);
                    grp_ints[k] = b.iadd(grp_ints[k], dot);
                }
            }
        }
    }

    for (k, &act_scale) in act_scales.iter().enumerate() {
        let grp_f32 = b.i32_to_f32(grp_ints[k]);
        let scaled = b.fmul_nc(act_scale, grp_f32);
        block_sums[k] = b.fadd_nc(block_sums[k], scaled);
    }
}

/// Emits coalesced 64-row `×` 4-token `PQ2_0` `×` `Q8_0` GEMM SPIR-V 1.6 words.
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(4), 1)`. Each weight word is loaded once
/// per K-block and reused across up to 4 consecutive tokens.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gemm_4tok_coalesced(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c6 = b.const_u32(6);
        let c48 = b.const_u32(48);
        let c63 = b.const_u32(63);
        let c544 = b.const_u32(544);

        let (tok_clamped, tok_act_bases) =
            clamp_four_token_act_bases(b, tok_base, tokens, act_words_per_token);
        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let lane4 = b.umul(lane, c4);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c544);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_off = b.umul(blk, c544);
            let tile_base = b.uadd(rg_base, blk_off);
            let w_scale = coalesced_pq2_scale(b, weights_buf, tile_base, lane);
            let blk_act_off = b.umul(blk, c48);
            let blk_act_bases = tok_act_bases.map(|base| b.uadd(base, blk_act_off));

            let mut block_sums = [f_zero; 4];
            for grp in 0_u32..4 {
                pq2_q8_0_4tok_group_step(
                    b,
                    weights_buf,
                    tile_base,
                    lane4,
                    act_buf,
                    blk_act_bases,
                    grp,
                    use_sdot,
                    &mut block_sums,
                );
            }

            for (&acc_var, &block_sum) in acc_vars.iter().zip(&block_sums) {
                let prev = b.load_var_f32(acc_var);
                let contrib = b.fmul_nc(w_scale, block_sum);
                let next = b.fadd_nc(prev, contrib);
                b.store_var(acc_var, next);
            }
        });

        for (&tk, &acc_var) in tok_clamped.iter().zip(&acc_vars) {
            let valid = b.u_lt(tk, tokens);
            b.emit_if(valid, |b| {
                let tok_out = b.umul(tk, rows);
                let out_idx = b.uadd(tok_out, row);
                let final_acc = b.load_var_f32(acc_var);
                b.store_sb_f32(out_buf, out_idx, final_acc);
            });
        }
    });

    b.finish()
}

#[derive(Clone, Copy)]
struct Q8_0WeightBlock {
    blk: u32,
    w_scale: u32,
    w_vec0: u32,
    w_vec1: u32,
}

fn load_q8_0_uvec4_weight_block(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    rg_vec_base: u32,
    coords: &Coalesced544LaneCoords,
    blk: u32,
) -> Q8_0WeightBlock {
    let c136 = b.const_u32(136);
    let tile_vec_off = b.umul(blk, c136);
    let tile_vec_base = b.uadd(rg_vec_base, tile_vec_off);
    let (w_scale, w_vec0, w_vec1) =
        load_coalesced_544_scale_and_vecs(b, weights_buf, tile_vec_base, coords);
    Q8_0WeightBlock {
        blk,
        w_scale,
        w_vec0,
        w_vec1,
    }
}

fn eval_q8_0_uvec4_block_on_demand(
    b: &mut ShaderBuilder,
    act_buf: u32,
    tok_act_vec_base: u32,
    weights: &Q8_0WeightBlock,
    use_sdot: bool,
) -> u32 {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let blk_act_vec_off = b.umul(weights.blk, c3);
    let blk_act_vec_base = b.uadd(tok_act_vec_base, blk_act_vec_off);

    let mut isum = b.const_i32(0);
    for half in 0_u32..2 {
        let w_vec = if half == 0 {
            weights.w_vec0
        } else {
            weights.w_vec1
        };
        let aw_off = if half == 0 { c1 } else { c2 };
        let aw_idx = b.uadd(blk_act_vec_base, aw_off);
        let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
        for comp in 0_u32..4 {
            let w_word = b.composite_extract(b.u32_t, w_vec, comp);
            let act_word = b.composite_extract(b.u32_t, aw_vec, comp);
            let dot = if use_sdot {
                b.sdot_packed(w_word, act_word)
            } else {
                portable_dot4_packed4_s8(b, w_word, act_word)
            };
            isum = b.iadd(isum, dot);
        }
    }

    let hdr_vec = b.load_sb_uvec4(act_buf, blk_act_vec_base);
    let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
    let act_scale = b.bitcast(b.f32_t, act_scale_u32);
    let d = b.fmul_nc(weights.w_scale, act_scale);
    let sum_f32 = b.i32_to_f32(isum);
    b.fmul_nc(d, sum_f32)
}

/// Emits coalesced 64-row `Q8_0` × `Q8_0` GEMV SPIR-V 1.6 words (`32`-element blocks, 2x K-unrolled).
///
/// Bindings: `0` read-only coalesced `Q8_0` weights (`136` `uvec4`s / `544` `u32` words per `(row_group_64, k_block_32)`
/// tile: `32` packed `f16` scale pairs + `2 × 64 × uvec4` `i8x4` payload words), `1` read-only `Q8Block`
/// (`12` `u32` / `3` `uvec4` per 32-element block), `2` writable `output` (`f32`).
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn q8_0_q8_0_gemv_coalesced(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let c136 = b.const_u32(136);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_base = b.umul(token, act_vecs_per_token);

        emit_2x_k_loop(
            b,
            c0,
            blocks_per_row,
            1,
            |b, blk| load_q8_0_uvec4_weight_block(b, weights_buf, rg_vec_base, &coords, blk),
            |b, weights| {
                let contrib = eval_q8_0_uvec4_block_on_demand(
                    b,
                    act_buf,
                    tok_act_vec_base,
                    &weights,
                    use_sdot,
                );
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, contrib);
                b.store_var(acc_var, next);
            },
        );

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let final_acc = b.load_var_f32(acc_var);
        b.store_sb_f32(out_buf, out_idx, final_acc);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Maintains clean SPIR-V emission decomposition for 4-token coalesced Q8_0xQ8_0 blocks."
)]
fn q8_0_q8_0_4tok_block_step(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    tile_base: u32,
    lane4: u32,
    w_scale: u32,
    act_buf: u32,
    blk_act_bases: [u32; 4],
    use_sdot: bool,
    acc_vars: [u32; 4],
) {
    let act_scales = blk_act_bases.map(|gb| {
        let u = b.load_sb_u32(act_buf, gb);
        b.bitcast(b.f32_t, u)
    });
    let mut int_sums = [b.const_i32(0); 4];

    for word_j in 0_u32..8 {
        let half_j = word_j / 4;
        let comp = word_j % 4;
        let w_off = b.const_u32(32 + half_j * 256 + comp);
        let w_lane_off = b.uadd(w_off, lane4);
        let w_idx = b.uadd(tile_base, w_lane_off);
        let w_word = b.load_sb_u32(weights_buf, w_idx);
        let act_off = b.const_u32(4 + word_j);

        if use_sdot {
            for (k, &gb) in blk_act_bases.iter().enumerate() {
                let act_idx = b.uadd(gb, act_off);
                let aw = b.load_sb_u32(act_buf, act_idx);
                let dot = b.sdot_packed(w_word, aw);
                int_sums[k] = b.iadd(int_sums[k], dot);
            }
        } else {
            let weights_i32 = unpack_packed4_s8_to_i32(b, w_word);
            for (k, &gb) in blk_act_bases.iter().enumerate() {
                let act_idx = b.uadd(gb, act_off);
                let aw = b.load_sb_u32(act_buf, act_idx);
                let dot = portable_dot4_i32_weights(b, weights_i32, aw);
                int_sums[k] = b.iadd(int_sums[k], dot);
            }
        }
    }

    for (k, (&acc_var, &act_scale)) in acc_vars.iter().zip(&act_scales).enumerate() {
        let d = b.fmul_nc(w_scale, act_scale);
        let sum_f32 = b.i32_to_f32(int_sums[k]);
        let contrib = b.fmul_nc(d, sum_f32);
        let prev = b.load_var_f32(acc_var);
        let next = b.fadd_nc(prev, contrib);
        b.store_var(acc_var, next);
    }
}

/// Emits coalesced 64-row × 4-token `Q8_0` × `Q8_0` GEMM SPIR-V 1.6 words.
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(4), 1)`. Each weight word is loaded once
/// per K-block and reused across up to 4 consecutive tokens.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn q8_0_q8_0_gemm_4tok_coalesced(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c6 = b.const_u32(6);
        let c12 = b.const_u32(12);
        let c63 = b.const_u32(63);
        let c544 = b.const_u32(544);

        let (tok_clamped, tok_act_bases) =
            clamp_four_token_act_bases(b, tok_base, tokens, act_words_per_token);
        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let lane4 = b.umul(lane, c4);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c544);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_off = b.umul(blk, c544);
            let tile_base = b.uadd(rg_base, blk_off);
            let w_scale = coalesced_pq2_scale(b, weights_buf, tile_base, lane);
            let blk_act_off = b.umul(blk, c12);
            let blk_act_bases = tok_act_bases.map(|base| b.uadd(base, blk_act_off));
            q8_0_q8_0_4tok_block_step(
                b,
                weights_buf,
                tile_base,
                lane4,
                w_scale,
                act_buf,
                blk_act_bases,
                use_sdot,
                acc_vars,
            );
        });

        for (&tk, &acc_var) in tok_clamped.iter().zip(&acc_vars) {
            let valid = b.u_lt(tk, tokens);
            b.emit_if(valid, |b| {
                let tok_out = b.umul(tk, rows);
                let out_idx = b.uadd(tok_out, row);
                let final_acc = b.load_var_f32(acc_var);
                b.store_sb_f32(out_buf, out_idx, final_acc);
            });
        }
    });

    b.finish()
}

fn finalize_ptq1_lane_vars(b: &mut ShaderBuilder, lane_vars: &[u32; 4], pinned_4lane: bool) -> u32 {
    if pinned_4lane {
        let l0 = b.load_var_f32(lane_vars[0]);
        let l1 = b.load_var_f32(lane_vars[1]);
        let l2 = b.load_var_f32(lane_vars[2]);
        let l3 = b.load_var_f32(lane_vars[3]);
        let s01 = b.fadd_nc(l0, l1);
        let s23 = b.fadd_nc(l2, l3);
        b.fadd_nc(s01, s23)
    } else {
        b.load_var_f32(lane_vars[0])
    }
}

#[derive(Clone, Copy)]
struct Ptq1WeightBlock {
    blk: u32,
    w_words: [u32; 7],
}

fn load_ptq1_uvec4_weight_words(b: &mut ShaderBuilder, weights_buf: u32, wbase: u32) -> [u32; 7] {
    std::array::from_fn(|j| {
        if j == 0 {
            b.load_sb_u32(weights_buf, wbase)
        } else {
            let off_c = b.const_u32(u32::try_from(j * 64).unwrap_or(0));
            let w_idx = b.uadd(wbase, off_c);
            b.load_sb_u32(weights_buf, w_idx)
        }
    })
}

fn load_ptq1_uvec4_gemv_weight_block(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    rg_base: u32,
    lane: u32,
    blk: u32,
) -> Ptq1WeightBlock {
    let c448 = b.const_u32(448);
    let blk_off = b.umul(blk, c448);
    let tile_base = b.uadd(rg_base, blk_off);
    let wbase = b.uadd(tile_base, lane);
    let w_words = load_ptq1_uvec4_weight_words(b, weights_buf, wbase);
    Ptq1WeightBlock { blk, w_words }
}

fn load_ptq1_q8_0_act_aw_vec(
    b: &mut ShaderBuilder,
    act_buf: u32,
    blk_act_vec_base: u32,
    grp: usize,
    in_grp: usize,
) -> u32 {
    let aw_off = b.const_u32(u32::try_from(grp * 3 + 1 + in_grp / 4).unwrap_or(0));
    let aw_idx = b.uadd(blk_act_vec_base, aw_off);
    b.load_sb_uvec4(act_buf, aw_idx)
}

fn load_ptq1_q8_0_act_scale(
    b: &mut ShaderBuilder,
    act_buf: u32,
    blk_act_vec_base: u32,
    grp: usize,
) -> u32 {
    let hdr_idx = if grp == 0 {
        blk_act_vec_base
    } else {
        let off_c = b.const_u32(u32::try_from(grp * 3).unwrap_or(0));
        b.uadd(blk_act_vec_base, off_c)
    };
    let hdr_vec = b.load_sb_uvec4(act_buf, hdr_idx);
    let scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
    b.bitcast(b.f32_t, scale_u32)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Accumulates one PTQ1_0 packed-trit word against a preloaded Q8_0 activation word."
)]
fn accum_ptq1_trits_with_act(
    b: &mut ShaderBuilder,
    packed_trits: u32,
    aw: u32,
    lane_idx: usize,
    use_sdot: bool,
    pinned_4lane: bool,
    lane_sums: &mut [u32; 4],
    isum: &mut u32,
) {
    let dot = dot_trit_lanes_with_act(b, packed_trits, aw, use_sdot);
    if pinned_4lane {
        lane_sums[lane_idx] = b.iadd(lane_sums[lane_idx], dot);
    } else {
        *isum = b.iadd(*isum, dot);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Applies group Q8_0 activation scale to 4-lane or 1-lane PTQ1_0 integer accumulators."
)]
fn finalize_ptq1_q8_0_group(
    b: &mut ShaderBuilder,
    w_scale: u32,
    act_scale: u32,
    pinned_4lane: bool,
    lane_sums: &[u32; 4],
    isum: u32,
    lane_vars: &[u32; 4],
    block_sum: &mut u32,
) {
    if pinned_4lane {
        let d = b.fmul_nc(w_scale, act_scale);
        for (&lane_var, &sum_val) in lane_vars.iter().zip(lane_sums) {
            let lane_f32 = b.i32_to_f32(sum_val);
            let prev = b.load_var_f32(lane_var);
            let next = b.fma(lane_f32, d, prev);
            b.store_var(lane_var, next);
        }
    } else {
        let grp_sum_f32 = b.i32_to_f32(isum);
        let scaled = b.fmul_nc(act_scale, grp_sum_f32);
        *block_sum = b.fadd_nc(*block_sum, scaled);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Streams one PTQ1_0 × Q8_0 block while loading each uniform act uvec4 on demand."
)]
fn eval_ptq1_q8_0_uvec4_gemv_block(
    b: &mut ShaderBuilder,
    act_buf: u32,
    tok_act_vec_base: u32,
    blk: u32,
    w_words: &[u32; 7],
    use_sdot: bool,
    pinned_4lane: bool,
    lane_vars: &[u32; 4],
) {
    let f_zero = b.const_f32(0.0);
    let i_zero = b.const_i32(0);
    let c12 = b.const_u32(12);
    let blk_act_vec_off = b.umul(blk, c12);
    let blk_act_vec_base = b.uadd(tok_act_vec_base, blk_act_vec_off);
    let mut block_sum = f_zero;
    let mut lane_sums = [i_zero; 4];
    let mut isum = i_zero;
    let mut cur_aw_vec = 0_u32;

    let w_scale = stream_ptq1_block_by_index(
        b,
        |_, j| w_words[j],
        |b, word_idx, packed_trits, w_scale| {
            let grp = word_idx / 8;
            let in_grp = word_idx % 8;
            if in_grp == 0 {
                if pinned_4lane {
                    lane_sums = [i_zero; 4];
                } else {
                    isum = i_zero;
                }
            }

            let lane_idx = word_idx % 4;
            if lane_idx == 0 {
                cur_aw_vec = load_ptq1_q8_0_act_aw_vec(b, act_buf, blk_act_vec_base, grp, in_grp);
            }
            let aw = b.composite_extract(b.u32_t, cur_aw_vec, u32::try_from(lane_idx).unwrap_or(0));
            accum_ptq1_trits_with_act(
                b,
                packed_trits,
                aw,
                lane_idx,
                use_sdot,
                pinned_4lane,
                &mut lane_sums,
                &mut isum,
            );

            if in_grp == 7 {
                let act_scale = load_ptq1_q8_0_act_scale(b, act_buf, blk_act_vec_base, grp);
                finalize_ptq1_q8_0_group(
                    b,
                    w_scale,
                    act_scale,
                    pinned_4lane,
                    &lane_sums,
                    isum,
                    lane_vars,
                    &mut block_sum,
                );
            }
        },
    );

    if !pinned_4lane {
        let prev = b.load_var_f32(lane_vars[0]);
        let contrib = b.fmul_nc(w_scale, block_sum);
        let next = b.fadd_nc(prev, contrib);
        b.store_var(lane_vars[0], next);
    }
}

fn load_ptq1_tile_word(b: &mut ShaderBuilder, buf: u32, wbase: u32, word_i: usize) -> u32 {
    let idx = if word_i == 0 {
        wbase
    } else {
        let off_c = b.const_u32(u32::try_from(word_i).unwrap_or(0) * 64);
        b.uadd(wbase, off_c)
    };
    b.load_sb_u32(buf, idx)
}

#[derive(Clone, Copy)]
struct Ptq1DualWeightBlock {
    blk: u32,
    gate_words: [u32; 7],
    up_words: [u32; 7],
}

fn load_ptq1_dual_weight_block(
    b: &mut ShaderBuilder,
    gate_buf: u32,
    up_buf: u32,
    rg_base: u32,
    lane: u32,
    blk: u32,
) -> Ptq1DualWeightBlock {
    let c448 = b.const_u32(448);
    let blk_off = b.umul(blk, c448);
    let tile_base = b.uadd(rg_base, blk_off);
    let wbase = b.uadd(tile_base, lane);
    let gate_words = load_ptq1_uvec4_weight_words(b, gate_buf, wbase);
    let up_words = load_ptq1_uvec4_weight_words(b, up_buf, wbase);
    Ptq1DualWeightBlock {
        blk,
        gate_words,
        up_words,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Streams dual PTQ1_0 gate+up blocks in lockstep while loading each uniform act uvec4 once on demand."
)]
fn eval_ptq1_q8_0_dual_uvec4_gemv_block(
    b: &mut ShaderBuilder,
    act_buf: u32,
    tok_act_vec_base: u32,
    weights: &Ptq1DualWeightBlock,
    use_sdot: bool,
    pinned_4lane: bool,
    gate_vars: &[u32; 4],
    up_vars: &[u32; 4],
) {
    let f_zero = b.const_f32(0.0);
    let i_zero = b.const_i32(0);
    let c12 = b.const_u32(12);
    let blk_act_vec_off = b.umul(weights.blk, c12);
    let blk_act_vec_base = b.uadd(tok_act_vec_base, blk_act_vec_off);
    let mut g_block_sum = f_zero;
    let mut u_block_sum = f_zero;
    let mut g_lane_sums = [i_zero; 4];
    let mut u_lane_sums = [i_zero; 4];
    let mut g_isum = i_zero;
    let mut u_isum = i_zero;
    let mut cur_aw_vec = 0_u32;

    let (g_scale, u_scale) = stream_ptq1_dual_block_by_index(
        b,
        pinned_4lane,
        |_, word_i| weights.gate_words[word_i],
        |_, word_i| weights.up_words[word_i],
        |b, word_idx, g_trits, u_trits, g_scale, u_scale| {
            let grp = word_idx / 8;
            let in_grp = word_idx % 8;
            if in_grp == 0 {
                if pinned_4lane {
                    g_lane_sums = [i_zero; 4];
                    u_lane_sums = [i_zero; 4];
                } else {
                    g_isum = i_zero;
                    u_isum = i_zero;
                }
            }

            let lane_idx = word_idx % 4;
            if lane_idx == 0 {
                cur_aw_vec = load_ptq1_q8_0_act_aw_vec(b, act_buf, blk_act_vec_base, grp, in_grp);
            }
            let aw = b.composite_extract(b.u32_t, cur_aw_vec, u32::try_from(lane_idx).unwrap_or(0));
            accum_ptq1_trits_with_act(
                b,
                g_trits,
                aw,
                lane_idx,
                use_sdot,
                pinned_4lane,
                &mut g_lane_sums,
                &mut g_isum,
            );
            accum_ptq1_trits_with_act(
                b,
                u_trits,
                aw,
                lane_idx,
                use_sdot,
                pinned_4lane,
                &mut u_lane_sums,
                &mut u_isum,
            );

            if in_grp == 7 {
                let act_scale = load_ptq1_q8_0_act_scale(b, act_buf, blk_act_vec_base, grp);
                finalize_ptq1_q8_0_group(
                    b,
                    g_scale,
                    act_scale,
                    pinned_4lane,
                    &g_lane_sums,
                    g_isum,
                    gate_vars,
                    &mut g_block_sum,
                );
                finalize_ptq1_q8_0_group(
                    b,
                    u_scale,
                    act_scale,
                    pinned_4lane,
                    &u_lane_sums,
                    u_isum,
                    up_vars,
                    &mut u_block_sum,
                );
            }
        },
    );

    if !pinned_4lane {
        for (vars, block_sum, w_scale) in [
            (gate_vars, g_block_sum, g_scale),
            (up_vars, u_block_sum, u_scale),
        ] {
            let prev = b.load_var_f32(vars[0]);
            let contrib = b.fmul_nc(w_scale, block_sum);
            let next = b.fadd_nc(prev, contrib);
            b.store_var(vars[0], next);
        }
    }
}

/// Emits coalesced 64-row `PTQ1_0` × `Q8_0` GEMV SPIR-V 1.6 words (`0%` weight overhead).
///
/// Bindings: `0` read-only coalesced `PTQ1_0` (`448` `u32`/block-tile), `1` read-only `Q8Block`
/// (`12` `u32` / `3` `uvec4` per 32-elem block), `2` writable `output` (`f32`).
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8_0_gemv_coalesced(use_sdot: bool, pinned_4lane: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let lane_vars = if pinned_4lane {
            [
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
            ]
        } else {
            let v = b.local_f32_var();
            [v, v, v, v]
        };
        let init_count = if pinned_4lane { 4 } else { 1 };
        for &var in &lane_vars[..init_count] {
            b.store_var(var, f_zero);
        }

        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let c448 = b.const_u32(448);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c448);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_base = b.umul(token, act_vecs_per_token);

        emit_2x_k_loop(
            b,
            c0,
            blocks_per_row,
            1,
            |b, blk| load_ptq1_uvec4_gemv_weight_block(b, weights_buf, rg_base, lane, blk),
            |b, w| {
                eval_ptq1_q8_0_uvec4_gemv_block(
                    b,
                    act_buf,
                    tok_act_vec_base,
                    w.blk,
                    &w.w_words,
                    use_sdot,
                    pinned_4lane,
                    &lane_vars,
                );
            },
        );

        let final_val = finalize_ptq1_lane_vars(b, &lane_vars, pinned_4lane);
        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        b.store_sb_f32(out_buf, out_idx, final_val);
    });

    b.finish()
}

/// Emits coalesced 64-row × 4-token `PTQ1_0` × `Q8_0` GEMM SPIR-V 1.6 words (`pinned_4lane` or standard).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(4), 1)`. Decodes each `PTQ1_0` block once
/// per K-block in streaming fashion and reuses each 4-trit group across up to 4 consecutive tokens.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8_0_gemm_4tok_coalesced(use_sdot: bool, pinned_4lane: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let lane_vars = if pinned_4lane {
            std::array::from_fn(|_| {
                [
                    b.local_f32_var(),
                    b.local_f32_var(),
                    b.local_f32_var(),
                    b.local_f32_var(),
                ]
            })
        } else {
            std::array::from_fn(|_| {
                let v = b.local_f32_var();
                [v, v, v, v]
            })
        };
        for row_vars in &lane_vars {
            let count = if pinned_4lane { 4 } else { 1 };
            for &var in &row_vars[..count] {
                b.store_var(var, f_zero);
            }
        }

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c6 = b.const_u32(6);
        let act_blk_words = b.const_u32(48);
        let c63 = b.const_u32(63);
        let c448 = b.const_u32(448);

        let (tok_clamped, tok_act_bases) =
            clamp_four_token_act_bases(b, tok_base, tokens, act_words_per_token);
        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c448);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_off = b.umul(blk, c448);
            let tile_base = b.uadd(rg_base, blk_off);
            let wbase = b.uadd(tile_base, lane);
            let blk_act_off = b.umul(blk, act_blk_words);
            let blk_act_bases = tok_act_bases.map(|base| b.uadd(base, blk_act_off));

            emit_ptq1_q8_0_stream_block(
                b,
                |b, idx| b.load_sb_u32(weights_buf, idx),
                |b, idx| b.load_sb_u32(act_buf, idx),
                wbase,
                64,
                blk_act_bases,
                use_sdot,
                pinned_4lane,
                &lane_vars,
            );
        });

        for (&tk, row_vars) in tok_clamped.iter().zip(&lane_vars) {
            let valid = b.u_lt(tk, tokens);
            b.emit_if(valid, |b| {
                let final_val = finalize_ptq1_lane_vars(b, row_vars, pinned_4lane);
                let tok_out = b.umul(tk, rows);
                let out_idx = b.uadd(tok_out, row);
                b.store_sb_f32(out_buf, out_idx, final_val);
            });
        }
    });

    b.finish()
}

/// Emits coalesced 64-row `PTQ1_0` × `Q8_K` GEMV SPIR-V 1.6 words (`0%` weight overhead).
///
/// Bindings: `0` read-only coalesced `PTQ1_0` (`448` `u32`/block-tile), `1` read-only `Q8KBlock`
/// (`65` `u32`/block), `2` writable `output` (`f32`).
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8k_gemv_coalesced(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let acc_var = b.local_f32_var();
        let sum_var = b.local_i32_var();
        let f_zero = b.const_f32(0.0);
        let i_zero = b.const_i32(0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c6 = b.const_u32(6);
        let c32 = b.const_u32(32);
        let c63 = b.const_u32(63);
        let c65 = b.const_u32(65);
        let c448 = b.const_u32(448);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c448);
        let tok_act_base = b.umul(token, act_words_per_token);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_off = b.umul(blk, c448);
            let tile_base = b.uadd(rg_base, blk_off);
            let wbase = b.uadd(tile_base, lane);

            let q8k_idx = b.ushr(blk, c1);
            let q8k_off = b.umul(q8k_idx, c65);
            let q8k_base = b.uadd(tok_act_base, q8k_off);
            let act_scale_u32 = b.load_sb_u32(act_buf, q8k_base);
            let act_scale = b.bitcast(b.f32_t, act_scale_u32);

            let half = b.uand(blk, c1);
            let half_off = b.umul(half, c32);
            let q8k_vals_start = b.uadd(q8k_base, c1);
            let act_vals_base = b.uadd(q8k_vals_start, half_off);

            b.store_var(sum_var, i_zero);
            let w_scale = stream_ptq1_block_strided(
                b,
                |b, idx| b.load_sb_u32(weights_buf, idx),
                wbase,
                64,
                |b, word_idx, lanes, _w_scale| {
                    let off_c = b.const_u32(u32::try_from(word_idx).unwrap_or(0));
                    let act_idx = b.uadd(act_vals_base, off_c);
                    let act_w = b.load_sb_u32(act_buf, act_idx);
                    let prev = b.load_var_i32(sum_var);
                    let dot = dot_trit_lanes_with_act(b, lanes, act_w, use_sdot);
                    let next = b.iadd(prev, dot);
                    b.store_var(sum_var, next);
                },
            );

            let sum_int = b.load_var_i32(sum_var);
            let sum_f32 = b.i32_to_f32(sum_int);
            let d = b.fmul_nc(w_scale, act_scale);
            let prev = b.load_var_f32(acc_var);
            let prod = b.fmul_nc(d, sum_f32);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc_var, next);
        });

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let final_acc = b.load_var_f32(acc_var);
        b.store_sb_f32(out_buf, out_idx, final_acc);
    });

    b.finish()
}

/// Emits 16-token double-buffered `uvec4` shared-weight `PQ2_0` × 4-plane `Q8_K` prefill GEMM SPIR-V 1.6 (`(64, 8, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(16), 1)`.
/// Uses `smem_w[2 * 136]` (`uvec4`, `4,352 B` workgroup shared memory) with 128-bit `uvec4`
/// weight staging and wave-uniform direct `uvec4` activation loads, with 1 barrier per K-block.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gemm_16tok_coalesced(use_sdot: bool, fused: bool, has_residual: bool) -> Vec<u32> {
    emit_pq2_q8k_ntok_gemm::<2>(use_sdot, fused, has_residual, NtokTileOrder::RowFirst)
}

/// Emits 16-token double-buffered `uvec4` shared-weight `Q8_0` × `Q8_0` prefill GEMM SPIR-V 1.6 words (`(64, 8, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(16), 1)`.
/// Uses `smem_w[2 * 136]` (`uvec4`, `4,352 B` workgroup shared memory) with 128-bit `uvec4`
/// weight staging and wave-uniform direct `uvec4` activation loads, with 1 barrier per K-block.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn q8_0_q8_0_gemm_16tok_coalesced(use_sdot: bool) -> Vec<u32> {
    emit_q8_0_q8_0_ntok_gemm::<2>(use_sdot, NtokTileOrder::RowFirst)
}

/// Emits 16-token double-buffered `uvec4` shared-weight `PTQ1_0` × `Q8_0` prefill GEMM SPIR-V 1.6 words (`(64, 8, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(16), 1)`.
/// Uses `smem_w[2 * 112]` (`uvec4`, `3,584 B` workgroup shared memory) with 128-bit `uvec4`
/// weight staging, streamed wave-uniform direct `uvec4` activation loads, and 1 barrier per K-block.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8_0_gemm_16tok_coalesced(use_sdot: bool, pinned_4lane: bool) -> Vec<u32> {
    emit_ptq1_q8_0_ntok_gemm::<2>(use_sdot, pinned_4lane, NtokTileOrder::RowFirst)
}

struct WorkgroupMultiTokIds<const K: usize> {
    lane: u32,
    tid: u32,
    row: u32,
    rows: u32,
    blocks_per_row: u32,
    tokens: u32,
    act_words_per_token: u32,
    rg_vec_base: u32,
    row_ok: u32,
    wg_ok: u32,
    tks: [u32; K],
}

/// Default row-tile band width (`4` x 128-row tiles = `512` rows) for L2-resident `128x32` GEMMs.
pub const GEMM_L2_ROW_TILE_BAND: u32 = 4;
const GEMM_L2_ROW_TILE_BAND_64: u32 = 8;

/// Bijective workgroup remap for L2-banded `[tok_tiles, row_tiles, 1]` dispatches.
///
/// Converts `(wid_x, wid_y)` into `(tok_tile, rg)` swept in row-bands of `band_width`
/// row-tiles so weight and activation strips stay L2-resident across token tiles.
#[must_use]
pub const fn banded_tile_coords(
    wid_x: u32,
    wid_y: u32,
    row_tiles: u32,
    tok_tiles: u32,
    band_width: u32,
) -> (u32, u32) {
    let row_tiles = if row_tiles == 0 { 1 } else { row_tiles };
    let tok_tiles = if tok_tiles == 0 { 1 } else { tok_tiles };
    let band_width = if band_width == 0 { 1 } else { band_width };
    let linear = wid_y * tok_tiles + wid_x;
    let band_wgs = band_width * tok_tiles;
    let band = linear / band_wgs;
    let in_band = linear - band * band_wgs;
    let band_rg_base = band * band_width;
    let rem_rgs = if band_rg_base < row_tiles {
        row_tiles - band_rg_base
    } else {
        1
    };
    let band_rows = if rem_rgs < band_width {
        rem_rgs
    } else {
        band_width
    };
    let tok_tile = in_band / band_rows;
    let rg = band_rg_base + (in_band - tok_tile * band_rows);
    (tok_tile, rg)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NtokTileOrder {
    RowFirst,
    RowBanded(u32),
}

fn compute_banded_tile_coords(
    b: &mut ShaderBuilder,
    rows: u32,
    tokens: u32,
    row_tile_shift: u32,
    tok_tile_stride: u32,
    band_width: u32,
) -> (u32, u32) {
    let wid = b.workgroup_id();
    let wid_x = b.load_input_component(wid, 0);
    let wid_y = b.load_input_component(wid, 1);
    let c1 = b.const_u32(1);
    let c_shift = b.const_u32(row_tile_shift);
    let c_row_m1 = b.const_u32((1_u32 << row_tile_shift) - 1);
    let c_band = b.const_u32(band_width.max(1));
    let c_tok_stride = b.const_u32(tok_tile_stride);
    let c_tok_m1 = b.const_u32(tok_tile_stride - 1);

    let rows_p = b.uadd(rows, c_row_m1);
    let raw_row_tiles = b.ushr(rows_p, c_shift);
    let row_tiles_zero = b.u_lt(raw_row_tiles, c1);
    let row_tiles = b.select(b.u32_t, row_tiles_zero, c1, raw_row_tiles);

    let toks_p = b.uadd(tokens, c_tok_m1);
    let raw_tok_tiles = b.udiv(toks_p, c_tok_stride);
    let tok_tiles_zero = b.u_lt(raw_tok_tiles, c1);
    let tok_tiles = b.select(b.u32_t, tok_tiles_zero, c1, raw_tok_tiles);

    let y_times_t = b.umul(wid_y, tok_tiles);
    let linear = b.uadd(y_times_t, wid_x);
    let band_wgs = b.umul(c_band, tok_tiles);
    let band = b.udiv(linear, band_wgs);
    let band_offset = b.umul(band, band_wgs);
    let in_band = b.usub(linear, band_offset);
    let band_rg_base = b.umul(band, c_band);
    let rem_raw = b.usub(row_tiles, band_rg_base);
    let has_rem = b.u_lt(band_rg_base, row_tiles);
    let rem_rgs = b.select(b.u32_t, has_rem, rem_raw, c1);
    let rem_lt_band = b.u_lt(rem_rgs, c_band);
    let band_rows = b.select(b.u32_t, rem_lt_band, rem_rgs, c_band);
    let tok_tile = b.udiv(in_band, band_rows);
    let tok_times_br = b.umul(tok_tile, band_rows);
    let rg_in_band = b.usub(in_band, tok_times_br);
    let rg = b.uadd(band_rg_base, rg_in_band);
    (tok_tile, rg)
}

fn setup_ntok_workgroup<const K: usize>(
    b: &mut ShaderBuilder,
    push_var: u32,
    tile_words: u32,
    tile_order: NtokTileOrder,
) -> WorkgroupMultiTokIds<K> {
    let wid = b.workgroup_id();
    let lid = b.local_invocation_id();
    let lane = b.load_input_component(lid, 0);
    let wy = b.load_input_component(lid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let k_u32 = u32::try_from(K).unwrap_or(1);
    let c_k = b.const_u32(k_u32);
    let c_tok_tile_stride = b.const_u32(8 * k_u32);
    let c64 = b.const_u32(64);

    let (tok_tile, rg) = match tile_order {
        NtokTileOrder::RowFirst => (
            b.load_input_component(wid, 1),
            b.load_input_component(wid, 0),
        ),
        NtokTileOrder::RowBanded(band_width) => {
            compute_banded_tile_coords(b, rows, tokens, 6, 8 * k_u32, band_width)
        }
    };

    let tid_hi = b.umul(wy, c64);
    let tid = b.uadd(tid_hi, lane);
    let rg_start = b.umul(rg, c64);
    let row = b.uadd(rg_start, lane);
    let tok_base = b.umul(tok_tile, c_tok_tile_stride);

    let wy_k = b.umul(wy, c_k);
    let tk0 = b.uadd(tok_base, wy_k);
    let tks = std::array::from_fn(|i| {
        if i == 0 {
            tk0
        } else {
            let off = b.const_u32(u32::try_from(i).unwrap_or(0));
            b.uadd(tk0, off)
        }
    });

    let tile_vecs = b.const_u32(tile_words / 4);
    let rg_tiles = b.umul(rg, blocks_per_row);
    let rg_vec_base = b.umul(rg_tiles, tile_vecs);

    let rg_ok = b.u_lt(rg_start, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let wg_ok = b.logical_and(rg_ok, tok_ok);
    let row_ok = b.u_lt(row, rows);

    WorkgroupMultiTokIds {
        lane,
        tid,
        row,
        rows,
        blocks_per_row,
        tokens,
        act_words_per_token,
        rg_vec_base,
        row_ok,
        wg_ok,
        tks,
    }
}

fn clamp_n_token_bases_from_tks<const K: usize>(
    b: &mut ShaderBuilder,
    tks: [u32; K],
    tokens: u32,
    stride: u32,
) -> [u32; K] {
    let c1 = b.const_u32(1);
    let last_tok = b.usub(tokens, c1);
    tks.map(|tk| {
        let ok = b.u_lt(tk, tokens);
        let clamped = b.select(b.u32_t, ok, tk, last_tok);
        b.umul(clamped, stride)
    })
}

fn select_four_with_type(b: &mut ShaderBuilder, res_t: u32, idx: u32, vals: [u32; 4]) -> u32 {
    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let is_0 = b.u_eq(idx, c0);
    let is_2 = b.u_eq(idx, c2);
    let low_lt2 = b.u_lt(idx, c2);
    let lo = b.select(res_t, is_0, vals[0], vals[1]);
    let hi = b.select(res_t, is_2, vals[2], vals[3]);
    b.select(res_t, low_lt2, lo, hi)
}

fn select_four_u32(b: &mut ShaderBuilder, idx: u32, vals: [u32; 4]) -> u32 {
    select_four_with_type(b, b.u32_t, idx, vals)
}

fn select_four_f32(b: &mut ShaderBuilder, idx: u32, vals: [u32; 4]) -> u32 {
    select_four_with_type(b, b.f32_t, idx, vals)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum SmemStageMode {
    Uvec4,
    ScalarU32,
}

fn store_uvec4_to_u32_smem(b: &mut ShaderBuilder, smem: u32, smem_u32_base: u32, vec: u32) {
    for comp in 0_u32..4 {
        let word = b.composite_extract(b.u32_t, vec, comp);
        let dst = if comp == 0 {
            smem_u32_base
        } else {
            let off = b.const_u32(comp);
            b.uadd(smem_u32_base, off)
        };
        b.store_wg_u32(smem, dst, word);
    }
}

fn stage_uvec4_into_smem(
    b: &mut ShaderBuilder,
    smem: u32,
    dst_vec: u32,
    vec: u32,
    stage_mode: SmemStageMode,
) {
    match stage_mode {
        SmemStageMode::Uvec4 => b.store_wg_uvec4(smem, dst_vec, vec),
        SmemStageMode::ScalarU32 => {
            let c2 = b.const_u32(2);
            let dst_u32 = b.ushl(dst_vec, c2);
            store_uvec4_to_u32_smem(b, smem, dst_u32, vec);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Loads initial uvec4 weight vectors into uvec4 or scalar u32 workgroup LDS."
)]
fn load_uvec4_to_smem(
    b: &mut ShaderBuilder,
    buf: u32,
    smem: u32,
    vec_base: u32,
    smem_vec_base: u32,
    tid: u32,
    vec_count: u32,
    stage_mode: SmemStageMode,
) {
    let limit = b.const_u32(vec_count);
    let ok = b.u_lt(tid, limit);
    b.emit_if(ok, |b| {
        let g_idx = b.uadd(vec_base, tid);
        let vec = b.load_sb_uvec4(buf, g_idx);
        let dst_vec = b.uadd(smem_vec_base, tid);
        stage_uvec4_into_smem(b, smem, dst_vec, vec, stage_mode);
    });
}

fn prefetch_uvec4_to_var(
    b: &mut ShaderBuilder,
    buf: u32,
    vec_base: u32,
    tid: u32,
    vec_count: u32,
    var: u32,
) {
    let limit = b.const_u32(vec_count);
    let ok = b.u_lt(tid, limit);
    b.emit_if(ok, |b| {
        let g_idx = b.uadd(vec_base, tid);
        let vec = b.load_sb_uvec4(buf, g_idx);
        b.store_var(var, vec);
    });
}

fn commit_var_to_smem_uvec4(
    b: &mut ShaderBuilder,
    smem: u32,
    smem_vec_base: u32,
    tid: u32,
    vec_count: u32,
    var: u32,
    stage_mode: SmemStageMode,
) {
    let limit = b.const_u32(vec_count);
    let ok = b.u_lt(tid, limit);
    b.emit_if(ok, |b| {
        let vec = b.load_var_uvec4(var);
        let dst_vec = b.uadd(smem_vec_base, tid);
        stage_uvec4_into_smem(b, smem, dst_vec, vec, stage_mode);
    });
}

fn coalesced_544_scale_and_vecs_from_wg(
    b: &mut ShaderBuilder,
    smem_w: u32,
    w_smem_vec_base: u32,
    coords: &Coalesced544LaneCoords,
) -> (u32, u32, u32) {
    let scale_idx = b.uadd(w_smem_vec_base, coords.scale_vec_off);
    let scale_vec = b.load_wg_uvec4(smem_w, scale_idx);
    let w0_idx = b.uadd(w_smem_vec_base, coords.w0_off);
    let w_vec0 = b.load_wg_uvec4(smem_w, w0_idx);
    let w1_idx = b.uadd(w_smem_vec_base, coords.w1_off);
    let w_vec1 = b.load_wg_uvec4(smem_w, w1_idx);

    let s_words = [
        b.composite_extract(b.u32_t, scale_vec, 0),
        b.composite_extract(b.u32_t, scale_vec, 1),
        b.composite_extract(b.u32_t, scale_vec, 2),
        b.composite_extract(b.u32_t, scale_vec, 3),
    ];
    let raw_pair = select_four_u32(b, coords.scale_comp, s_words);
    let (s_ev, s_od) = b.unpack_half_pair(raw_pair);
    let w_scale = b.select(b.f32_t, coords.is_odd, s_od, s_ev);
    (w_scale, w_vec0, w_vec1)
}

fn store_ntok_outputs<const K: usize, F>(
    b: &mut ShaderBuilder,
    out_buf: u32,
    res_buf: Option<u32>,
    ids: &WorkgroupMultiTokIds<K>,
    mut read_final: F,
) where
    F: FnMut(&mut ShaderBuilder, usize) -> u32,
{
    for (tok_idx, &tk) in ids.tks.iter().enumerate() {
        let tok_ok = b.u_lt(tk, ids.tokens);
        let out_ok = b.logical_and(ids.row_ok, tok_ok);
        b.emit_if(out_ok, |b| {
            let tok_out = b.umul(tk, ids.rows);
            let out_idx = b.uadd(tok_out, ids.row);
            let final_val = read_final(b, tok_idx);
            store_maybe_residual_f32(b, out_buf, res_buf, out_idx, final_val);
        });
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Double-buffered shared-weight K-loop supporting both uvec4 and scalar u32 workgroup LDS staging."
)]
fn emit_double_buffered_uvec4_k_loop<const K: usize, F>(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    smem_w: u32,
    ids: &WorkgroupMultiTokIds<K>,
    tile_vecs: u32,
    act_blk_vecs: u32,
    stage_mode: SmemStageMode,
    mut emit_block: F,
) where
    F: FnMut(&mut ShaderBuilder, u32, [u32; K]),
{
    let w_pre = b.local_uvec4_var();
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let w_tile_vecs = b.const_u32(tile_vecs);
    let w_cur_stride = match stage_mode {
        SmemStageMode::Uvec4 => w_tile_vecs,
        SmemStageMode::ScalarU32 => b.const_u32(tile_vecs * 4),
    };
    let act_blk_vecs_c = b.const_u32(act_blk_vecs);

    let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
    let tok_act_vec_bases =
        clamp_n_token_bases_from_tks(b, ids.tks, ids.tokens, act_vecs_per_token);

    // Each local Y lane owns a consecutive pair or quartet. Fully inactive
    // lanes still stage every weight and participate in both barriers.
    let has_tokens = b.u_lt(ids.tks[0], ids.tokens);
    let computes = b.logical_and(has_tokens, ids.row_ok);
    let has_any_blk = b.u_lt(c0, ids.blocks_per_row);
    b.emit_if(has_any_blk, |b| {
        load_uvec4_to_smem(
            b,
            weights_buf,
            smem_w,
            ids.rg_vec_base,
            c0,
            ids.tid,
            tile_vecs,
            stage_mode,
        );
        b.workgroup_barrier();

        b.emit_for_range(c0, ids.blocks_per_row, c1, |b, blk| {
            let cur_buf = b.uand(blk, c1);
            let next_buf = b.uxor(cur_buf, c1);
            let next_blk = b.uadd(blk, c1);
            let has_next = b.u_lt(next_blk, ids.blocks_per_row);

            b.emit_if(has_next, |b| {
                let next_vec_off = b.umul(next_blk, w_tile_vecs);
                let next_vec_base = b.uadd(ids.rg_vec_base, next_vec_off);
                prefetch_uvec4_to_var(b, weights_buf, next_vec_base, ids.tid, tile_vecs, w_pre);
            });

            b.emit_if(computes, |b| {
                let w_cur_base = b.umul(cur_buf, w_cur_stride);
                let act_vec_off = b.umul(blk, act_blk_vecs_c);
                let act_blk_vec_bases = tok_act_vec_bases.map(|base| b.uadd(base, act_vec_off));
                emit_block(b, w_cur_base, act_blk_vec_bases);
            });

            b.emit_if(has_next, |b| {
                let w_next_base = b.umul(next_buf, w_tile_vecs);
                commit_var_to_smem_uvec4(
                    b,
                    smem_w,
                    w_next_base,
                    ids.tid,
                    tile_vecs,
                    w_pre,
                    stage_mode,
                );
                b.workgroup_barrier();
            });
        });
    });
}

struct WorkgroupMultiTok128Ids {
    lane: u32,
    tid: u32,
    row_a: u32,
    row_b: u32,
    rows: u32,
    blocks_per_row: u32,
    tokens: u32,
    act_words_per_token: u32,
    rg_a_vec_base: u32,
    rg_b_vec_base: u32,
    has_rg_b: u32,
    row_a_ok: u32,
    row_b_ok: u32,
    wg_ok: u32,
    tks: [u32; 4],
}

fn setup_ntok_128_workgroup(b: &mut ShaderBuilder, push_var: u32) -> WorkgroupMultiTok128Ids {
    setup_ntok_128_workgroup_with_stride(b, push_var, 136)
}

fn setup_ntok_128_workgroup_with_stride(
    b: &mut ShaderBuilder,
    push_var: u32,
    vecs_per_rg_blk: u32,
) -> WorkgroupMultiTok128Ids {
    let lid = b.local_invocation_id();
    let lane = b.load_input_component(lid, 0);
    let wy = b.load_input_component(lid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let (tok_tile, rg128) =
        compute_banded_tile_coords(b, rows, tokens, 7, 32, GEMM_L2_ROW_TILE_BAND);
    let c1 = b.const_u32(1);
    let c4 = b.const_u32(4);
    let c32 = b.const_u32(32);
    let c64 = b.const_u32(64);
    let c128 = b.const_u32(128);
    let vecs_per_rg_blk_c = b.const_u32(vecs_per_rg_blk);

    let tid_hi = b.umul(wy, c64);
    let tid = b.uadd(tid_hi, lane);
    let top_rg_start = b.umul(rg128, c128);
    let bot_rg_start = b.uadd(top_rg_start, c64);
    let row_a = b.uadd(top_rg_start, lane);
    let row_b = b.uadd(bot_rg_start, lane);
    let tok_base = b.umul(tok_tile, c32);

    let wy_k = b.umul(wy, c4);
    let tk0 = b.uadd(tok_base, wy_k);
    let tks = std::array::from_fn(|i| {
        if i == 0 {
            tk0
        } else {
            let off = b.const_u32(u32::try_from(i).unwrap_or(0));
            b.uadd(tk0, off)
        }
    });

    let rg_a = b.ushl(rg128, c1);
    let rg_stride = b.umul(blocks_per_row, vecs_per_rg_blk_c);
    let top_rg_vec_base = b.umul(rg_a, rg_stride);
    let bot_rg_vec_base = b.uadd(top_rg_vec_base, rg_stride);
    let has_rg_b = b.u_lt(bot_rg_start, rows);

    let rg_ok = b.u_lt(top_rg_start, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let wg_ok = b.logical_and(rg_ok, tok_ok);
    let top_row_ok = b.u_lt(row_a, rows);
    let bot_row_ok = b.u_lt(row_b, rows);

    WorkgroupMultiTok128Ids {
        lane,
        tid,
        row_a,
        row_b,
        rows,
        blocks_per_row,
        tokens,
        act_words_per_token,
        rg_a_vec_base: top_rg_vec_base,
        rg_b_vec_base: bot_rg_vec_base,
        has_rg_b,
        row_a_ok: top_row_ok,
        row_b_ok: bot_row_ok,
        wg_ok,
        tks,
    }
}

fn store_ntok_128_outputs<F>(
    b: &mut ShaderBuilder,
    out_buf: u32,
    res_buf: Option<u32>,
    ids: &WorkgroupMultiTok128Ids,
    mut read_final: F,
) where
    F: FnMut(&mut ShaderBuilder, usize) -> (u32, u32),
{
    for (tok_idx, &tk) in ids.tks.iter().enumerate() {
        let tok_ok = b.u_lt(tk, ids.tokens);
        let tok_out = b.umul(tk, ids.rows);
        let (val_a, val_b) = read_final(b, tok_idx);
        let write_top = b.logical_and(ids.row_a_ok, tok_ok);
        b.emit_if(write_top, |b| {
            let out_idx = b.uadd(tok_out, ids.row_a);
            store_maybe_residual_f32(b, out_buf, res_buf, out_idx, val_a);
        });
        let write_bot = b.logical_and(ids.row_b_ok, tok_ok);
        b.emit_if(write_bot, |b| {
            let out_idx = b.uadd(tok_out, ids.row_b);
            store_maybe_residual_f32(b, out_buf, res_buf, out_idx, val_b);
        });
    }
}

fn emit_double_buffered_128_uvec4_k_loop<F>(
    b: &mut ShaderBuilder,
    weights_buf: u32,
    smem_w: u32,
    ids: &WorkgroupMultiTok128Ids,
    act_blk_vecs: u32,
    mut emit_block: F,
) where
    F: FnMut(&mut ShaderBuilder, [u32; 2], [u32; 4]),
{
    let w_pre = b.local_uvec4_var();
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c136 = b.const_u32(136);
    let c272 = b.const_u32(272);
    let act_blk_vecs_c = b.const_u32(act_blk_vecs);

    let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
    let tok_act_vec_bases =
        clamp_n_token_bases_from_tks(b, ids.tks, ids.tokens, act_vecs_per_token);

    let in_a = b.u_lt(ids.tid, c136);
    let in_272 = b.u_lt(ids.tid, c272);
    let is_b = b.u_ge(ids.tid, c136);
    let b_allowed = b.logical_or(in_a, ids.has_rg_b);
    let load_ok = b.logical_and(in_272, b_allowed);
    let tid_sub_136 = b.usub(ids.tid, c136);
    let local_vec = b.select(b.u32_t, is_b, tid_sub_136, ids.tid);
    let src_rg_base = b.select(b.u32_t, is_b, ids.rg_b_vec_base, ids.rg_a_vec_base);

    // If A is past the last matrix row then B is also past it. Absent B
    // groups alias A in LDS so masked results never read unstaged memory.
    let has_tokens = b.u_lt(ids.tks[0], ids.tokens);
    let computes = b.logical_and(has_tokens, ids.row_a_ok);
    let b_offset = b.select(b.u32_t, ids.has_rg_b, c136, c0);
    let has_any_blk = b.u_lt(c0, ids.blocks_per_row);
    b.emit_if(has_any_blk, |b| {
        b.emit_if(load_ok, |b| {
            let g_idx = b.uadd(src_rg_base, local_vec);
            let vec = b.load_sb_uvec4(weights_buf, g_idx);
            b.store_wg_uvec4(smem_w, ids.tid, vec);
        });
        b.workgroup_barrier();

        b.emit_for_range(c0, ids.blocks_per_row, c1, |b, blk| {
            let cur_buf = b.uand(blk, c1);
            let next_buf = b.uxor(cur_buf, c1);
            let next_blk = b.uadd(blk, c1);
            let has_next = b.u_lt(next_blk, ids.blocks_per_row);

            b.emit_if(has_next, |b| {
                b.emit_if(load_ok, |b| {
                    let next_vec_off = b.umul(next_blk, c136);
                    let next_rg_base = b.uadd(src_rg_base, next_vec_off);
                    let g_idx = b.uadd(next_rg_base, local_vec);
                    let vec = b.load_sb_uvec4(weights_buf, g_idx);
                    b.store_var(w_pre, vec);
                });
            });

            b.emit_if(computes, |b| {
                let w_a = b.umul(cur_buf, c272);
                let w_b = b.uadd(w_a, b_offset);
                let act_vec_off = b.umul(blk, act_blk_vecs_c);
                let act_blk_vec_bases = tok_act_vec_bases.map(|base| b.uadd(base, act_vec_off));
                emit_block(b, [w_a, w_b], act_blk_vec_bases);
            });

            b.emit_if(has_next, |b| {
                b.emit_if(load_ok, |b| {
                    let w_next_base = b.umul(next_buf, c272);
                    let dst = b.uadd(w_next_base, ids.tid);
                    let vec = b.load_var_uvec4(w_pre);
                    b.store_wg_uvec4(smem_w, dst, vec);
                });
                b.workgroup_barrier();
            });
        });
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Inner shared-weight K-block accumulation helper for 16-token and 32-token PQ2 x Q8K GEMM with wave-uniform global activation loads."
)]
fn emit_pq2_q8k_ntok_block<const K: usize>(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    w_smem_vec_base: u32,
    coords: &Coalesced544LaneCoords,
    act_blk_vec_bases: [u32; K],
    acc_vars: [u32; K],
    use_sdot: bool,
    fused: bool,
) {
    let (w_scale, w_vec0, w_vec1) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_smem_vec_base, coords);
    let mut isums = [b.const_i32(0); K];

    for word_j in 0_u32..8 {
        let w_vec = if word_j < 4 { w_vec0 } else { w_vec1 };
        let pq_word = b.composite_extract(b.u32_t, w_vec, word_j % 4);
        let q = coalesced_pq2_unpack_4digits(b, pq_word);
        let plane_vec_off = b.const_u32(1 + word_j);

        for (&a_base, isum) in act_blk_vec_bases.iter().zip(&mut isums) {
            let p_idx = b.uadd(a_base, plane_vec_off);
            let plane_vec = b.load_sb_uvec4(act_buf, p_idx);
            *isum = dot_pq2_4digits_acc_vec(b, q, plane_vec, *isum, use_sdot);
        }
    }

    for ((&a_base, &int_sum), &av) in act_blk_vec_bases.iter().zip(&isums).zip(&acc_vars) {
        let hdr_vec = b.load_sb_uvec4(act_buf, a_base);
        let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
        let act_scale = b.bitcast(b.f32_t, act_scale_u32);
        let hsum_u32 = b.composite_extract(b.u32_t, hdr_vec, 1);
        let half_sum = b.bitcast(b.i32_t, hsum_u32);
        let corrected = b.isub(int_sum, half_sum);
        let float_dot = b.i32_to_f32(corrected);
        let d = b.fmul_nc(w_scale, act_scale);
        let prev = b.load_var_f32(av);
        let next = if fused {
            b.fma(d, float_dot, prev)
        } else {
            let prod = b.fmul_nc(d, float_dot);
            b.fadd_nc(prev, prod)
        };
        b.store_var(av, next);
    }
}

fn emit_pq2_q8k_ntok_gemm<const K: usize>(
    use_sdot: bool,
    fused: bool,
    has_residual: bool,
    tile_order: NtokTileOrder,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let res_buf = has_residual.then(|| b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly));

    let smem_w = b.workgroup_uvec4_array(2 * 136);
    let ids = setup_ntok_workgroup::<K>(&mut b, push_var, 544, tile_order);

    b.emit_if(ids.wg_ok, |b| {
        let acc_vars: [u32; K] = std::array::from_fn(|_| b.local_f32_var());
        let f_zero = b.const_f32(0.0);
        for &av in &acc_vars {
            b.store_var(av, f_zero);
        }
        let coords = coalesced_544_lane_coords(b, ids.lane);

        emit_double_buffered_uvec4_k_loop(
            b,
            weights_buf,
            smem_w,
            &ids,
            136,
            9,
            SmemStageMode::Uvec4,
            |b, w_cur_base, act_blk_vec_bases| {
                emit_pq2_q8k_ntok_block(
                    b,
                    smem_w,
                    act_buf,
                    w_cur_base,
                    &coords,
                    act_blk_vec_bases,
                    acc_vars,
                    use_sdot,
                    fused,
                );
            },
        );

        store_ntok_outputs(b, out_buf, res_buf, &ids, |b, tok_idx| {
            b.load_var_f32(acc_vars[tok_idx])
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

/// Emits 32-token double-buffered `uvec4` shared-weight `PQ2_0` × 4-plane `Q8_K` prefill GEMM SPIR-V 1.6 (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(64), 1)`.
/// Uses `smem_w[2 * 136]` (`uvec4`, `4,352 B` workgroup shared memory) with 128-bit `uvec4`
/// weight staging and wave-uniform direct `uvec4` activation loads, with 1 barrier per K-block.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gemm_32tok_coalesced(use_sdot: bool, fused: bool, has_residual: bool) -> Vec<u32> {
    emit_pq2_q8k_ntok_gemm::<4>(
        use_sdot,
        fused,
        has_residual,
        NtokTileOrder::RowBanded(GEMM_L2_ROW_TILE_BAND_64),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "2-row/thread 128x32 PQ2_0 x Q8K block accumulation sharing every activation uvec4 load across both row groups."
)]
fn emit_pq2_q8k_128x32_block(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    [w_cur_base, w_b_base]: [u32; 2],
    coords: &Coalesced544LaneCoords,
    act_blk_vec_bases: [u32; 4],
    acc_a: [u32; 4],
    acc_b: [u32; 4],
    use_sdot: bool,
    fused: bool,
) {
    let (w_scale_a, w_vec0_a, w_vec1_a) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_cur_base, coords);
    let (w_scale_b, w_vec0_b, w_vec1_b) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_b_base, coords);
    let mut isums_a = [b.const_i32(0); 4];
    let mut isums_b = [b.const_i32(0); 4];

    for word_j in 0_u32..8 {
        let sel_a = if word_j < 4 { w_vec0_a } else { w_vec1_a };
        let sel_b = if word_j < 4 { w_vec0_b } else { w_vec1_b };
        let pq_a = b.composite_extract(b.u32_t, sel_a, word_j % 4);
        let pq_b = b.composite_extract(b.u32_t, sel_b, word_j % 4);
        let q_a = coalesced_pq2_unpack_4digits(b, pq_a);
        let q_b = coalesced_pq2_unpack_4digits(b, pq_b);
        let plane_vec_off = b.const_u32(1 + word_j);

        for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
            let p_idx = b.uadd(a_base, plane_vec_off);
            let plane_vec = b.load_sb_uvec4(act_buf, p_idx);
            let planes: [u32; 4] = std::array::from_fn(|digit| {
                b.composite_extract(b.u32_t, plane_vec, u32::try_from(digit).unwrap_or(0))
            });
            isums_a[k] = dot_pq2_4digits_acc_words(b, q_a, planes, isums_a[k], use_sdot);
            isums_b[k] = dot_pq2_4digits_acc_words(b, q_b, planes, isums_b[k], use_sdot);
        }
    }

    for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
        let hdr_vec = b.load_sb_uvec4(act_buf, a_base);
        let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
        let act_scale = b.bitcast(b.f32_t, act_scale_u32);
        let hsum_u32 = b.composite_extract(b.u32_t, hdr_vec, 1);
        let half_sum = b.bitcast(b.i32_t, hsum_u32);
        for (int_sum, w_scale, av) in [
            (isums_a[k], w_scale_a, acc_a[k]),
            (isums_b[k], w_scale_b, acc_b[k]),
        ] {
            let corrected = b.isub(int_sum, half_sum);
            let float_dot = b.i32_to_f32(corrected);
            let d = b.fmul_nc(w_scale, act_scale);
            let prev = b.load_var_f32(av);
            let next = if fused {
                b.fma(d, float_dot, prev)
            } else {
                let prod = b.fmul_nc(d, float_dot);
                b.fadd_nc(prev, prod)
            };
            b.store_var(av, next);
        }
    }
}

/// Emits 2-row/thread `128x32` double-buffered `uvec4` shared-weight `PQ2_0` × 4-plane `Q8_K` prefill GEMM (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(128), 1)`.
/// Uses `smem_w[2 * 272]` (`uvec4`, `8,704 B` workgroup shared memory) staging two consecutive
/// 64-row groups per K-block and reusing every activation `uvec4` load across both row groups.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gemm_32tok_128x32_coalesced(
    use_sdot: bool,
    fused: bool,
    has_residual: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let res_buf = has_residual.then(|| b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly));

    let smem_w = b.workgroup_uvec4_array(2 * 272);
    let ids = setup_ntok_128_workgroup(&mut b, push_var);

    b.emit_if(ids.wg_ok, |b| {
        let acc_a: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let acc_b: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let f_zero = b.const_f32(0.0);
        for (&va, &vb) in acc_a.iter().zip(&acc_b) {
            b.store_var(va, f_zero);
            b.store_var(vb, f_zero);
        }
        let coords = coalesced_544_lane_coords(b, ids.lane);

        emit_double_buffered_128_uvec4_k_loop(
            b,
            weights_buf,
            smem_w,
            &ids,
            9,
            |b, w_cur_base, act_blk_vec_bases| {
                emit_pq2_q8k_128x32_block(
                    b,
                    smem_w,
                    act_buf,
                    w_cur_base,
                    &coords,
                    act_blk_vec_bases,
                    acc_a,
                    acc_b,
                    use_sdot,
                    fused,
                );
            },
        );

        store_ntok_128_outputs(b, out_buf, res_buf, &ids, |b, tok_idx| {
            (
                b.load_var_f32(acc_a[tok_idx]),
                b.load_var_f32(acc_b[tok_idx]),
            )
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

#[expect(
    clippy::too_many_arguments,
    reason = "Inner shared-weight K-block accumulation helper for 16-token and 32-token Q8_0 x Q8_0 GEMM with streamed wave-uniform activation loads."
)]
fn emit_q8_0_q8_0_ntok_block<const K: usize>(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    w_smem_vec_base: u32,
    coords: &Coalesced544LaneCoords,
    act_blk_vec_bases: [u32; K],
    acc_vars: [u32; K],
    use_sdot: bool,
) {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let (w_scale, w_vec0, w_vec1) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_smem_vec_base, coords);

    let mut isums = [b.const_i32(0); K];
    for half in 0_u32..2 {
        let w_vec = if half == 0 { w_vec0 } else { w_vec1 };
        let aw_off = if half == 0 { c1 } else { c2 };
        let w_words: [u32; 4] = std::array::from_fn(|comp| {
            b.composite_extract(b.u32_t, w_vec, u32::try_from(comp).unwrap_or(0))
        });

        for (&a_base, isum) in act_blk_vec_bases.iter().zip(&mut isums) {
            let aw_idx = b.uadd(a_base, aw_off);
            let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
            for (comp, &w_word) in w_words.iter().enumerate() {
                let aw = b.composite_extract(b.u32_t, aw_vec, u32::try_from(comp).unwrap_or(0));
                let dot = if use_sdot {
                    b.sdot_packed(w_word, aw)
                } else {
                    portable_dot4_packed4_s8(b, w_word, aw)
                };
                *isum = b.iadd(*isum, dot);
            }
        }
    }

    for ((&a_base, &int_sum), &av) in act_blk_vec_bases.iter().zip(&isums).zip(&acc_vars) {
        let hdr_vec = b.load_sb_uvec4(act_buf, a_base);
        let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
        let act_scale = b.bitcast(b.f32_t, act_scale_u32);
        let d = b.fmul_nc(w_scale, act_scale);
        let sum_f32 = b.i32_to_f32(int_sum);
        let contrib = b.fmul_nc(d, sum_f32);
        let prev = b.load_var_f32(av);
        let next = b.fadd_nc(prev, contrib);
        b.store_var(av, next);
    }
}

fn emit_q8_0_q8_0_ntok_gemm<const K: usize>(use_sdot: bool, tile_order: NtokTileOrder) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_w = b.workgroup_uvec4_array(2 * 136);
    let ids = setup_ntok_workgroup::<K>(&mut b, push_var, 544, tile_order);

    b.emit_if(ids.wg_ok, |b| {
        let acc_vars: [u32; K] = std::array::from_fn(|_| b.local_f32_var());
        let f_zero = b.const_f32(0.0);
        for &av in &acc_vars {
            b.store_var(av, f_zero);
        }
        let coords = coalesced_544_lane_coords(b, ids.lane);

        emit_double_buffered_uvec4_k_loop(
            b,
            weights_buf,
            smem_w,
            &ids,
            136,
            3,
            SmemStageMode::Uvec4,
            |b, w_cur_base, act_blk_vec_bases| {
                emit_q8_0_q8_0_ntok_block(
                    b,
                    smem_w,
                    act_buf,
                    w_cur_base,
                    &coords,
                    act_blk_vec_bases,
                    acc_vars,
                    use_sdot,
                );
            },
        );

        store_ntok_outputs(b, out_buf, None, &ids, |b, tok_idx| {
            b.load_var_f32(acc_vars[tok_idx])
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

/// Emits 32-token double-buffered `uvec4` shared-weight `Q8_0` × `Q8_0` prefill GEMM SPIR-V 1.6 (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(64), 1)`.
/// Uses `smem_w[2 * 136]` (`uvec4`, `4,352 B` workgroup shared memory) with 128-bit `uvec4`
/// weight staging and wave-uniform direct `uvec4` activation loads, with 1 barrier per K-block.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn q8_0_q8_0_gemm_32tok_coalesced(use_sdot: bool) -> Vec<u32> {
    emit_q8_0_q8_0_ntok_gemm::<4>(use_sdot, NtokTileOrder::RowBanded(GEMM_L2_ROW_TILE_BAND_64))
}

#[expect(
    clippy::too_many_arguments,
    reason = "2-row/thread 128x32 Q8_0 x Q8_0 block accumulation sharing every activation uvec4 load across both row groups."
)]
fn emit_q8_0_q8_0_128x32_block(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    [w_cur_base, w_b_base]: [u32; 2],
    coords: &Coalesced544LaneCoords,
    act_blk_vec_bases: [u32; 4],
    acc_a: [u32; 4],
    acc_b: [u32; 4],
    use_sdot: bool,
) {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let (w_scale_a, w_vec0_a, w_vec1_a) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_cur_base, coords);
    let (w_scale_b, w_vec0_b, w_vec1_b) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_b_base, coords);

    let mut isums_a = [b.const_i32(0); 4];
    let mut isums_b = [b.const_i32(0); 4];
    for half in 0_u32..2 {
        let sel_a = if half == 0 { w_vec0_a } else { w_vec1_a };
        let sel_b = if half == 0 { w_vec0_b } else { w_vec1_b };
        let aw_off = if half == 0 { c1 } else { c2 };
        let w_words_a: [u32; 4] = std::array::from_fn(|comp| {
            b.composite_extract(b.u32_t, sel_a, u32::try_from(comp).unwrap_or(0))
        });
        let w_words_b: [u32; 4] = std::array::from_fn(|comp| {
            b.composite_extract(b.u32_t, sel_b, u32::try_from(comp).unwrap_or(0))
        });

        for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
            let aw_idx = b.uadd(a_base, aw_off);
            let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
            for comp in 0_usize..4 {
                let aw = b.composite_extract(b.u32_t, aw_vec, u32::try_from(comp).unwrap_or(0));
                let (dot_a, dot_b) = if use_sdot {
                    (
                        b.sdot_packed(w_words_a[comp], aw),
                        b.sdot_packed(w_words_b[comp], aw),
                    )
                } else {
                    (
                        portable_dot4_packed4_s8(b, w_words_a[comp], aw),
                        portable_dot4_packed4_s8(b, w_words_b[comp], aw),
                    )
                };
                isums_a[k] = b.iadd(isums_a[k], dot_a);
                isums_b[k] = b.iadd(isums_b[k], dot_b);
            }
        }
    }

    for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
        let hdr_vec = b.load_sb_uvec4(act_buf, a_base);
        let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
        let act_scale = b.bitcast(b.f32_t, act_scale_u32);
        for (int_sum, w_scale, av) in [
            (isums_a[k], w_scale_a, acc_a[k]),
            (isums_b[k], w_scale_b, acc_b[k]),
        ] {
            let d = b.fmul_nc(w_scale, act_scale);
            let sum_f32 = b.i32_to_f32(int_sum);
            let contrib = b.fmul_nc(d, sum_f32);
            let prev = b.load_var_f32(av);
            let next = b.fadd_nc(prev, contrib);
            b.store_var(av, next);
        }
    }
}

/// Emits 2-row/thread `128x32` double-buffered `uvec4` shared-weight `Q8_0` × `Q8_0` prefill GEMM (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(128), 1)`.
/// Uses `smem_w[2 * 272]` (`uvec4`, `8,704 B` workgroup shared memory) staging two consecutive
/// 64-row groups per K-block and reusing every activation `uvec4` load across both row groups.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn q8_0_q8_0_gemm_32tok_128x32_coalesced(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_w = b.workgroup_uvec4_array(2 * 272);
    let ids = setup_ntok_128_workgroup(&mut b, push_var);

    b.emit_if(ids.wg_ok, |b| {
        let acc_a: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let acc_b: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let f_zero = b.const_f32(0.0);
        for (&va, &vb) in acc_a.iter().zip(&acc_b) {
            b.store_var(va, f_zero);
            b.store_var(vb, f_zero);
        }
        let coords = coalesced_544_lane_coords(b, ids.lane);

        emit_double_buffered_128_uvec4_k_loop(
            b,
            weights_buf,
            smem_w,
            &ids,
            3,
            |b, w_cur_base, act_blk_vec_bases| {
                emit_q8_0_q8_0_128x32_block(
                    b,
                    smem_w,
                    act_buf,
                    w_cur_base,
                    &coords,
                    act_blk_vec_bases,
                    acc_a,
                    acc_b,
                    use_sdot,
                );
            },
        );

        store_ntok_128_outputs(b, out_buf, None, &ids, |b, tok_idx| {
            (
                b.load_var_f32(acc_a[tok_idx]),
                b.load_var_f32(acc_b[tok_idx]),
            )
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

#[expect(
    clippy::too_many_arguments,
    reason = "Inner shared-weight K-block accumulation helper for 16-token and 32-token PQ2 x Q8_0 GEMM with streamed wave-uniform activation loads."
)]
fn emit_pq2_q8_0_ntok_block<const K: usize>(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    w_smem_vec_base: u32,
    coords: &Coalesced544LaneCoords,
    act_blk_vec_bases: [u32; K],
    acc_vars: [u32; K],
    use_sdot: bool,
) {
    let f_zero = b.const_f32(0.0);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let (w_scale, w_vec0, w_vec1) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_smem_vec_base, coords);
    let mut block_sums = [f_zero; K];

    for grp in 0_u32..4 {
        let mut grp_ints = [b.const_i32(0); K];

        for pair_idx in 0_u32..2 {
            let word_j = grp * 2 + pair_idx;
            let w_vec = if word_j < 4 { w_vec0 } else { w_vec1 };
            let pq_word = b.composite_extract(b.u32_t, w_vec, word_j % 4);
            let raw_bytes = [
                pq_word,
                b.ushr(pq_word, c8),
                b.ushr(pq_word, c16),
                b.ushr(pq_word, c24),
            ];
            let aw_vec_off = b.const_u32(grp * 3 + 1 + pair_idx);
            if use_sdot {
                let packed_bytes = raw_bytes.map(|rb| swar_pack_4x2bit_to_4xi8(b, rb));
                for (&a_base, grp_int) in act_blk_vec_bases.iter().zip(&mut grp_ints) {
                    let a_idx = b.uadd(a_base, aw_vec_off);
                    let aw_vec = b.load_sb_uvec4(act_buf, a_idx);
                    for (comp, &pb) in packed_bytes.iter().enumerate() {
                        let comp_u32 = u32::try_from(comp).unwrap_or(0);
                        let aw = b.composite_extract(b.u32_t, aw_vec, comp_u32);
                        let dot = b.sdot_packed(pb, aw);
                        *grp_int = b.iadd(*grp_int, dot);
                    }
                }
            } else {
                let unpacked = raw_bytes.map(|rb| unpack_2bit_byte_to_i32_weights(b, rb));
                for (&a_base, grp_int) in act_blk_vec_bases.iter().zip(&mut grp_ints) {
                    let a_idx = b.uadd(a_base, aw_vec_off);
                    let aw_vec = b.load_sb_uvec4(act_buf, a_idx);
                    for (comp, &ws) in unpacked.iter().enumerate() {
                        let comp_u32 = u32::try_from(comp).unwrap_or(0);
                        let aw = b.composite_extract(b.u32_t, aw_vec, comp_u32);
                        let dot = portable_dot4_i32_weights(b, ws, aw);
                        *grp_int = b.iadd(*grp_int, dot);
                    }
                }
            }
        }

        let hdr_off = b.const_u32(grp * 3);
        for (k, (&a_base, &grp_int)) in act_blk_vec_bases.iter().zip(&grp_ints).enumerate() {
            let s_idx = b.uadd(a_base, hdr_off);
            let hdr_vec = b.load_sb_uvec4(act_buf, s_idx);
            let u = b.composite_extract(b.u32_t, hdr_vec, 0);
            let act_scale = b.bitcast(b.f32_t, u);
            let grp_f32 = b.i32_to_f32(grp_int);
            let scaled = b.fmul_nc(act_scale, grp_f32);
            block_sums[k] = b.fadd_nc(block_sums[k], scaled);
        }
    }

    for (&acc_var, &block_sum) in acc_vars.iter().zip(&block_sums) {
        let prev = b.load_var_f32(acc_var);
        let contrib = b.fmul_nc(w_scale, block_sum);
        let next = b.fadd_nc(prev, contrib);
        b.store_var(acc_var, next);
    }
}

fn emit_pq2_q8_0_ntok_gemm<const K: usize>(use_sdot: bool, tile_order: NtokTileOrder) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_w = b.workgroup_uvec4_array(2 * 136);
    let ids = setup_ntok_workgroup::<K>(&mut b, push_var, 544, tile_order);

    b.emit_if(ids.wg_ok, |b| {
        let acc_vars: [u32; K] = std::array::from_fn(|_| b.local_f32_var());
        let f_zero = b.const_f32(0.0);
        for &av in &acc_vars {
            b.store_var(av, f_zero);
        }
        let coords = coalesced_544_lane_coords(b, ids.lane);

        emit_double_buffered_uvec4_k_loop(
            b,
            weights_buf,
            smem_w,
            &ids,
            136,
            12,
            SmemStageMode::Uvec4,
            |b, w_cur_base, act_blk_vec_bases| {
                emit_pq2_q8_0_ntok_block(
                    b,
                    smem_w,
                    act_buf,
                    w_cur_base,
                    &coords,
                    act_blk_vec_bases,
                    acc_vars,
                    use_sdot,
                );
            },
        );

        store_ntok_outputs(b, out_buf, None, &ids, |b, tok_idx| {
            b.load_var_f32(acc_vars[tok_idx])
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

/// Emits 16-token double-buffered `uvec4` shared-weight `PQ2_0` × `Q8_0` prefill GEMM SPIR-V 1.6 (`(64, 8, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(16), 1)`.
/// Uses `smem_w[2 * 136]` (`uvec4`, `4,352 B` workgroup shared memory) with 128-bit `uvec4`
/// weight staging and streamed wave-uniform direct `uvec4` activation loads.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gemm_16tok_coalesced(use_sdot: bool) -> Vec<u32> {
    emit_pq2_q8_0_ntok_gemm::<2>(use_sdot, NtokTileOrder::RowFirst)
}

/// Emits 32-token double-buffered `uvec4` shared-weight `PQ2_0` × `Q8_0` prefill GEMM SPIR-V 1.6 (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(64), 1)`.
/// Uses `smem_w[2 * 136]` (`uvec4`, `4,352 B` workgroup shared memory) with 128-bit `uvec4`
/// weight staging and streamed wave-uniform direct `uvec4` activation loads.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gemm_32tok_coalesced(use_sdot: bool) -> Vec<u32> {
    emit_pq2_q8_0_ntok_gemm::<4>(use_sdot, NtokTileOrder::RowBanded(GEMM_L2_ROW_TILE_BAND_64))
}

#[expect(
    clippy::too_many_arguments,
    reason = "2-row/thread 128x32 PQ2_0 x Q8_0 block accumulation sharing every activation uvec4 load across both row groups."
)]
fn emit_pq2_q8_0_128x32_block(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    [w_cur_base, w_b_base]: [u32; 2],
    coords: &Coalesced544LaneCoords,
    act_blk_vec_bases: [u32; 4],
    acc_a: [u32; 4],
    acc_b: [u32; 4],
    use_sdot: bool,
) {
    let f_zero = b.const_f32(0.0);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let (w_scale_a, w_vec0_a, w_vec1_a) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_cur_base, coords);
    let (w_scale_b, w_vec0_b, w_vec1_b) =
        coalesced_544_scale_and_vecs_from_wg(b, smem_w, w_b_base, coords);
    let mut block_sums_a = [f_zero; 4];
    let mut block_sums_b = [f_zero; 4];

    for grp in 0_u32..4 {
        let mut grp_ints_a = [b.const_i32(0); 4];
        let mut grp_ints_b = [b.const_i32(0); 4];

        for pair_idx in 0_u32..2 {
            let word_j = grp * 2 + pair_idx;
            let sel_a = if word_j < 4 { w_vec0_a } else { w_vec1_a };
            let sel_b = if word_j < 4 { w_vec0_b } else { w_vec1_b };
            let pq_a = b.composite_extract(b.u32_t, sel_a, word_j % 4);
            let pq_b = b.composite_extract(b.u32_t, sel_b, word_j % 4);
            let raw_a = [pq_a, b.ushr(pq_a, c8), b.ushr(pq_a, c16), b.ushr(pq_a, c24)];
            let raw_b = [pq_b, b.ushr(pq_b, c8), b.ushr(pq_b, c16), b.ushr(pq_b, c24)];
            let aw_vec_off = b.const_u32(grp * 3 + 1 + pair_idx);
            if use_sdot {
                let packed_a = raw_a.map(|rb| swar_pack_4x2bit_to_4xi8(b, rb));
                let packed_b = raw_b.map(|rb| swar_pack_4x2bit_to_4xi8(b, rb));
                for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                    let a_idx = b.uadd(a_base, aw_vec_off);
                    let aw_vec = b.load_sb_uvec4(act_buf, a_idx);
                    for comp in 0_usize..4 {
                        let aw =
                            b.composite_extract(b.u32_t, aw_vec, u32::try_from(comp).unwrap_or(0));
                        let dot_a = b.sdot_packed(packed_a[comp], aw);
                        let dot_b = b.sdot_packed(packed_b[comp], aw);
                        grp_ints_a[k] = b.iadd(grp_ints_a[k], dot_a);
                        grp_ints_b[k] = b.iadd(grp_ints_b[k], dot_b);
                    }
                }
            } else {
                let unpacked_a = raw_a.map(|rb| unpack_2bit_byte_to_i32_weights(b, rb));
                let unpacked_b = raw_b.map(|rb| unpack_2bit_byte_to_i32_weights(b, rb));
                for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                    let a_idx = b.uadd(a_base, aw_vec_off);
                    let aw_vec = b.load_sb_uvec4(act_buf, a_idx);
                    for comp in 0_usize..4 {
                        let aw =
                            b.composite_extract(b.u32_t, aw_vec, u32::try_from(comp).unwrap_or(0));
                        let dot_a = portable_dot4_i32_weights(b, unpacked_a[comp], aw);
                        let dot_b = portable_dot4_i32_weights(b, unpacked_b[comp], aw);
                        grp_ints_a[k] = b.iadd(grp_ints_a[k], dot_a);
                        grp_ints_b[k] = b.iadd(grp_ints_b[k], dot_b);
                    }
                }
            }
        }

        let hdr_off = b.const_u32(grp * 3);
        for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
            let s_idx = b.uadd(a_base, hdr_off);
            let hdr_vec = b.load_sb_uvec4(act_buf, s_idx);
            let u = b.composite_extract(b.u32_t, hdr_vec, 0);
            let act_scale = b.bitcast(b.f32_t, u);
            for (grp_int, block_sum) in [
                (grp_ints_a[k], &mut block_sums_a[k]),
                (grp_ints_b[k], &mut block_sums_b[k]),
            ] {
                let grp_f32 = b.i32_to_f32(grp_int);
                let scaled = b.fmul_nc(act_scale, grp_f32);
                *block_sum = b.fadd_nc(*block_sum, scaled);
            }
        }
    }

    for k in 0_usize..4 {
        for (av, block_sum, w_scale) in [
            (acc_a[k], block_sums_a[k], w_scale_a),
            (acc_b[k], block_sums_b[k], w_scale_b),
        ] {
            let prev = b.load_var_f32(av);
            let contrib = b.fmul_nc(w_scale, block_sum);
            let next = b.fadd_nc(prev, contrib);
            b.store_var(av, next);
        }
    }
}

/// Emits 2-row/thread `128x32` double-buffered `uvec4` shared-weight `PQ2_0` × `Q8_0` prefill GEMM (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(128), 1)`.
/// Uses `smem_w[2 * 272]` (`uvec4`, `8,704 B` workgroup shared memory) staging two consecutive
/// 64-row groups per K-block and reusing every activation `uvec4` load across both row groups.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gemm_32tok_128x32_coalesced(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_w = b.workgroup_uvec4_array(2 * 272);
    let ids = setup_ntok_128_workgroup(&mut b, push_var);

    b.emit_if(ids.wg_ok, |b| {
        let acc_a: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let acc_b: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let f_zero = b.const_f32(0.0);
        for (&va, &vb) in acc_a.iter().zip(&acc_b) {
            b.store_var(va, f_zero);
            b.store_var(vb, f_zero);
        }
        let coords = coalesced_544_lane_coords(b, ids.lane);

        emit_double_buffered_128_uvec4_k_loop(
            b,
            weights_buf,
            smem_w,
            &ids,
            12,
            |b, w_cur_base, act_blk_vec_bases| {
                emit_pq2_q8_0_128x32_block(
                    b,
                    smem_w,
                    act_buf,
                    w_cur_base,
                    &coords,
                    act_blk_vec_bases,
                    acc_a,
                    acc_b,
                    use_sdot,
                );
            },
        );

        store_ntok_128_outputs(b, out_buf, None, &ids, |b, tok_idx| {
            (
                b.load_var_f32(acc_a[tok_idx]),
                b.load_var_f32(acc_b[tok_idx]),
            )
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

#[expect(
    clippy::too_many_arguments,
    reason = "Inner shared-weight K-block accumulation helper for 16-token and 32-token PTQ1_0 x Q8_0 GEMM with streamed wave-uniform activation loads."
)]
fn emit_ptq1_q8_0_ntok_block<const K: usize>(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    w_cur_u32_base: u32,
    lane: u32,
    act_blk_vec_bases: [u32; K],
    use_sdot: bool,
    pinned_4lane: bool,
    lane_vars: &[[u32; 4]; K],
) {
    let w_lane_u32_base = b.uadd(w_cur_u32_base, lane);

    let f_zero = b.const_f32(0.0);
    let i_zero = b.const_i32(0);
    let mut block_sums = [f_zero; K];
    let mut lane_sums = [[i_zero; 4]; K];
    let mut isums = [i_zero; K];
    let mut trit_buf = [0_u32; 4];

    let w_scale = stream_ptq1_block_by_index(
        b,
        |b, j| {
            let idx = if j == 0 {
                w_lane_u32_base
            } else {
                let off = b.const_u32(u32::try_from(j * 64).unwrap_or(0));
                b.uadd(w_lane_u32_base, off)
            };
            b.load_wg_u32(smem_w, idx)
        },
        |b, word_idx, packed_trits, w_scale| {
            let grp = word_idx / 8;
            let in_grp = word_idx % 8;
            if in_grp == 0 {
                if pinned_4lane {
                    lane_sums = [[i_zero; 4]; K];
                } else {
                    isums = [i_zero; K];
                }
            }

            let lane_idx = word_idx % 4;
            trit_buf[lane_idx] = packed_trits;
            if lane_idx == 3 {
                let aw_off = b.const_u32(u32::try_from(grp * 3 + 1 + in_grp / 4).unwrap_or(0));
                if use_sdot {
                    let packed_ws = trit_buf.map(|pt| swar_bias_minus_one(b, pt));
                    for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                        let aw_idx = b.uadd(a_base, aw_off);
                        let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
                        for (sub, &packed_w) in packed_ws.iter().enumerate() {
                            let comp_u32 = u32::try_from(sub).unwrap_or(0);
                            let aw = b.composite_extract(b.u32_t, aw_vec, comp_u32);
                            let dot = b.sdot_packed(packed_w, aw);
                            if pinned_4lane {
                                lane_sums[k][sub] = b.iadd(lane_sums[k][sub], dot);
                            } else {
                                isums[k] = b.iadd(isums[k], dot);
                            }
                        }
                    }
                } else {
                    for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                        let aw_idx = b.uadd(a_base, aw_off);
                        let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
                        for (sub, &pt) in trit_buf.iter().enumerate() {
                            let comp_u32 = u32::try_from(sub).unwrap_or(0);
                            let aw = b.composite_extract(b.u32_t, aw_vec, comp_u32);
                            let w_i32 = unpack_packed_trits_to_i32_weights(b, pt);
                            let dot = portable_dot4_i32_weights(b, w_i32, aw);
                            if pinned_4lane {
                                lane_sums[k][sub] = b.iadd(lane_sums[k][sub], dot);
                            } else {
                                isums[k] = b.iadd(isums[k], dot);
                            }
                        }
                    }
                }
            }

            if in_grp == 7 {
                let hdr_off = b.const_u32(u32::try_from(grp * 3).unwrap_or(0));
                for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                    let hdr_idx = b.uadd(a_base, hdr_off);
                    let hdr_vec = b.load_sb_uvec4(act_buf, hdr_idx);
                    let u = b.composite_extract(b.u32_t, hdr_vec, 0);
                    let act_scale = b.bitcast(b.f32_t, u);
                    if pinned_4lane {
                        let d = b.fmul_nc(w_scale, act_scale);
                        for (&lane_var, &sum_val) in lane_vars[k].iter().zip(&lane_sums[k]) {
                            let lane_f32 = b.i32_to_f32(sum_val);
                            let prev = b.load_var_f32(lane_var);
                            let next = b.fma(lane_f32, d, prev);
                            b.store_var(lane_var, next);
                        }
                    } else {
                        let grp_sum_f32 = b.i32_to_f32(isums[k]);
                        let scaled = b.fmul_nc(act_scale, grp_sum_f32);
                        block_sums[k] = b.fadd_nc(block_sums[k], scaled);
                    }
                }
            }
        },
    );

    if !pinned_4lane {
        for (row_vars, &block_sum) in lane_vars.iter().zip(&block_sums) {
            let prev = b.load_var_f32(row_vars[0]);
            let contrib = b.fmul_nc(w_scale, block_sum);
            let next = b.fadd_nc(prev, contrib);
            b.store_var(row_vars[0], next);
        }
    }
}

fn emit_ptq1_q8_0_ntok_gemm<const K: usize>(
    use_sdot: bool,
    pinned_4lane: bool,
    tile_order: NtokTileOrder,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_w = b.workgroup_u32_array(2 * 448);
    let ids = setup_ntok_workgroup::<K>(&mut b, push_var, 448, tile_order);

    b.emit_if(ids.wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let lane_vars: [[u32; 4]; K] = if pinned_4lane {
            std::array::from_fn(|_| {
                [
                    b.local_f32_var(),
                    b.local_f32_var(),
                    b.local_f32_var(),
                    b.local_f32_var(),
                ]
            })
        } else {
            std::array::from_fn(|_| {
                let v = b.local_f32_var();
                [v, v, v, v]
            })
        };
        for row_vars in &lane_vars {
            let count = if pinned_4lane { 4 } else { 1 };
            for &var in &row_vars[..count] {
                b.store_var(var, f_zero);
            }
        }

        emit_double_buffered_uvec4_k_loop(
            b,
            weights_buf,
            smem_w,
            &ids,
            112,
            12,
            SmemStageMode::ScalarU32,
            |b, w_cur_base, act_blk_vec_bases| {
                emit_ptq1_q8_0_ntok_block(
                    b,
                    smem_w,
                    act_buf,
                    w_cur_base,
                    ids.lane,
                    act_blk_vec_bases,
                    use_sdot,
                    pinned_4lane,
                    &lane_vars,
                );
            },
        );

        store_ntok_outputs(b, out_buf, None, &ids, |b, tok_idx| {
            finalize_ptq1_lane_vars(b, &lane_vars[tok_idx], pinned_4lane)
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

/// Emits 32-token double-buffered scalar `u32` shared-weight `PTQ1_0` × `Q8_0` prefill GEMM SPIR-V 1.6 (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(64), 1)`.
/// Uses `smem_w[2 * 448]` (`u32`, `3,584 B` workgroup shared memory) with 128-bit `uvec4`
/// weight prefetch unpacked to scalar `u32` LDS reads, streamed wave-uniform direct `uvec4`
/// activation loads, and 1 barrier per K-block.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8_0_gemm_32tok_coalesced(use_sdot: bool, pinned_4lane: bool) -> Vec<u32> {
    emit_ptq1_q8_0_ntok_gemm::<4>(
        use_sdot,
        pinned_4lane,
        NtokTileOrder::RowBanded(GEMM_L2_ROW_TILE_BAND_64),
    )
}

struct Ptq1RowDecoder {
    w6_head: u32,
    w_scale: u32,
    lo: [u32; 4],
    hi: [u32; 4],
    lo2: [u32; 2],
    hi2: [u32; 2],
    pair: u32,
}

#[derive(Clone, Copy)]
struct Ptq1RowStepConsts {
    m00ff: u32,
    mask_low_byte: u32,
    mask_hi_byte: u32,
    c3: u32,
    c8: u32,
    c16: u32,
    c24: u32,
    mask_trit: u32,
}

impl Ptq1RowDecoder {
    fn load_wg_word(b: &mut ShaderBuilder, smem_w: u32, w_lane_u32_base: u32, j: usize) -> u32 {
        let idx = if j == 0 {
            w_lane_u32_base
        } else {
            let off = b.const_u32(u32::try_from(j * 64).unwrap_or(0));
            b.uadd(w_lane_u32_base, off)
        };
        b.load_wg_u32(smem_w, idx)
    }

    fn init_from_wg(b: &mut ShaderBuilder, smem_w: u32, w_lane_u32_base: u32) -> Self {
        let m00ff = b.const_u32(0x00FF_00FF);
        let c8 = b.const_u32(8);
        let c16 = b.const_u32(16);
        let w6_head = Self::load_wg_word(b, smem_w, w_lane_u32_base, 6);
        let w_scale_u16 = b.ushr(w6_head, c16);
        let w_scale = b.unpack_half_low(w_scale_u16);
        let mut lo = [0_u32; 4];
        let mut hi = [0_u32; 4];
        for g in 0_usize..4 {
            let wg = Self::load_wg_word(b, smem_w, w_lane_u32_base, g);
            lo[g] = b.uand(wg, m00ff);
            let wg_s8 = b.ushr(wg, c8);
            hi[g] = b.uand(wg_s8, m00ff);
        }
        Self {
            w6_head,
            w_scale,
            lo,
            hi,
            lo2: [0; 2],
            hi2: [0; 2],
            pair: 0,
        }
    }

    fn step(
        &mut self,
        b: &mut ShaderBuilder,
        smem_w: u32,
        w_lane_u32_base: u32,
        word_idx: usize,
        consts: Ptq1RowStepConsts,
    ) -> u32 {
        let Ptq1RowStepConsts {
            m00ff,
            mask_low_byte,
            mask_hi_byte,
            c3,
            c8,
            c16,
            c24,
            mask_trit,
        } = consts;
        if word_idx < 20 {
            let g = word_idx % 4;
            let (next_lo, next_hi, packed) = step_ptq1_pair_trits(
                b, self.lo[g], self.hi[g], c3, c8, c16, c24, m00ff, mask_trit,
            );
            self.lo[g] = next_lo;
            self.hi[g] = next_hi;
            return packed;
        }
        if word_idx == 20 {
            for g2 in 0_usize..2 {
                let wg = Self::load_wg_word(b, smem_w, w_lane_u32_base, 4 + g2);
                self.lo2[g2] = b.uand(wg, m00ff);
                let wg_s8 = b.ushr(wg, c8);
                self.hi2[g2] = b.uand(wg_s8, m00ff);
            }
        }
        if word_idx < 30 {
            let g2 = (word_idx - 20) % 2;
            let (next_lo, next_hi, packed) = step_ptq1_pair_trits(
                b,
                self.lo2[g2],
                self.hi2[g2],
                c3,
                c8,
                c16,
                c24,
                m00ff,
                mask_trit,
            );
            self.lo2[g2] = next_lo;
            self.hi2[g2] = next_hi;
            return packed;
        }
        if word_idx == 30 {
            let b24 = b.uand(self.w6_head, mask_low_byte);
            let b25_masked = b.uand(self.w6_head, mask_hi_byte);
            let b25_shifted = b.ushl(b25_masked, c8);
            self.pair = b.uor(b24, b25_shifted);
        }
        let mut d_pair = [(0_u32, 0_u32); 2];
        for slot in &mut d_pair {
            self.pair = b.umul(self.pair, c3);
            let pair_s8 = b.ushr(self.pair, c8);
            let ev = b.uand(pair_s8, mask_trit);
            let pair_s24 = b.ushr(self.pair, c24);
            let od = b.uand(pair_s24, mask_trit);
            self.pair = b.uand(self.pair, m00ff);
            *slot = (ev, od);
        }
        let d01 = b.ushl(d_pair[0].1, c8);
        let w_01 = b.uor(d_pair[0].0, d01);
        let d2 = b.ushl(d_pair[1].0, c16);
        let d3 = b.ushl(d_pair[1].1, c24);
        let w_23 = b.uor(d2, d3);
        b.uor(w_01, w_23)
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "2-row/thread 128x32 PTQ1_0 x Q8_0 block accumulation sharing every activation uvec4 load across both row groups."
)]
fn emit_ptq1_q8_0_128x32_block(
    b: &mut ShaderBuilder,
    smem_w: u32,
    act_buf: u32,
    [w_top_u32_base, w_bot_u32_base]: [u32; 2],
    lane: u32,
    act_blk_vec_bases: [u32; 4],
    use_sdot: bool,
    pinned_4lane: bool,
    lane_vars_a: &[[u32; 4]; 4],
    lane_vars_b: &[[u32; 4]; 4],
) {
    let w_lane_a = b.uadd(w_top_u32_base, lane);
    let w_lane_b = b.uadd(w_bot_u32_base, lane);
    let mut dec_a = Ptq1RowDecoder::init_from_wg(b, smem_w, w_lane_a);
    let mut dec_b = Ptq1RowDecoder::init_from_wg(b, smem_w, w_lane_b);
    let w_scale_a = dec_a.w_scale;
    let w_scale_b = dec_b.w_scale;

    let step_consts = Ptq1RowStepConsts {
        m00ff: b.const_u32(0x00FF_00FF),
        mask_low_byte: b.const_u32(0xFF),
        mask_hi_byte: b.const_u32(0xFF00),
        c3: b.const_u32(3),
        c8: b.const_u32(8),
        c16: b.const_u32(16),
        c24: b.const_u32(24),
        mask_trit: b.const_u32(3),
    };

    let f_zero = b.const_f32(0.0);
    let i_zero = b.const_i32(0);
    let mut block_sums_a = [f_zero; 4];
    let mut block_sums_b = [f_zero; 4];
    let mut lane_sums_a = [[i_zero; 4]; 4];
    let mut lane_sums_b = [[i_zero; 4]; 4];
    let mut isums_a = [i_zero; 4];
    let mut isums_b = [i_zero; 4];
    let mut trit_buf_a = [0_u32; 4];
    let mut trit_buf_b = [0_u32; 4];

    for word_idx in 0_usize..32 {
        let grp = word_idx / 8;
        let in_grp = word_idx % 8;
        if in_grp == 0 {
            if pinned_4lane {
                lane_sums_a = [[i_zero; 4]; 4];
                lane_sums_b = [[i_zero; 4]; 4];
            } else {
                isums_a = [i_zero; 4];
                isums_b = [i_zero; 4];
            }
        }
        let lane_idx = word_idx % 4;
        trit_buf_a[lane_idx] = dec_a.step(b, smem_w, w_lane_a, word_idx, step_consts);
        trit_buf_b[lane_idx] = dec_b.step(b, smem_w, w_lane_b, word_idx, step_consts);

        if lane_idx == 3 {
            let aw_off = b.const_u32(u32::try_from(grp * 3 + 1 + in_grp / 4).unwrap_or(0));
            if use_sdot {
                let packed_a = trit_buf_a.map(|pt| swar_bias_minus_one(b, pt));
                let packed_b = trit_buf_b.map(|pt| swar_bias_minus_one(b, pt));
                for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                    let aw_idx = b.uadd(a_base, aw_off);
                    let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
                    for sub in 0_usize..4 {
                        let comp_u32 = u32::try_from(sub).unwrap_or(0);
                        let aw = b.composite_extract(b.u32_t, aw_vec, comp_u32);
                        let dot_a = b.sdot_packed(packed_a[sub], aw);
                        let dot_b = b.sdot_packed(packed_b[sub], aw);
                        if pinned_4lane {
                            lane_sums_a[k][sub] = b.iadd(lane_sums_a[k][sub], dot_a);
                            lane_sums_b[k][sub] = b.iadd(lane_sums_b[k][sub], dot_b);
                        } else {
                            isums_a[k] = b.iadd(isums_a[k], dot_a);
                            isums_b[k] = b.iadd(isums_b[k], dot_b);
                        }
                    }
                }
            } else {
                let unpacked_a = trit_buf_a.map(|pt| unpack_packed_trits_to_i32_weights(b, pt));
                let unpacked_b = trit_buf_b.map(|pt| unpack_packed_trits_to_i32_weights(b, pt));
                for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                    let aw_idx = b.uadd(a_base, aw_off);
                    let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
                    for sub in 0_usize..4 {
                        let comp_u32 = u32::try_from(sub).unwrap_or(0);
                        let aw = b.composite_extract(b.u32_t, aw_vec, comp_u32);
                        let dot_a = portable_dot4_i32_weights(b, unpacked_a[sub], aw);
                        let dot_b = portable_dot4_i32_weights(b, unpacked_b[sub], aw);
                        if pinned_4lane {
                            lane_sums_a[k][sub] = b.iadd(lane_sums_a[k][sub], dot_a);
                            lane_sums_b[k][sub] = b.iadd(lane_sums_b[k][sub], dot_b);
                        } else {
                            isums_a[k] = b.iadd(isums_a[k], dot_a);
                            isums_b[k] = b.iadd(isums_b[k], dot_b);
                        }
                    }
                }
            }
        }

        if in_grp == 7 {
            let hdr_off = b.const_u32(u32::try_from(grp * 3).unwrap_or(0));
            for (k, &a_base) in act_blk_vec_bases.iter().enumerate() {
                let hdr_idx = b.uadd(a_base, hdr_off);
                let hdr_vec = b.load_sb_uvec4(act_buf, hdr_idx);
                let u = b.composite_extract(b.u32_t, hdr_vec, 0);
                let act_scale = b.bitcast(b.f32_t, u);
                if pinned_4lane {
                    let d_a = b.fmul_nc(w_scale_a, act_scale);
                    let d_b = b.fmul_nc(w_scale_b, act_scale);
                    for ((&va, &sa), (&vb, &sb)) in lane_vars_a[k]
                        .iter()
                        .zip(&lane_sums_a[k])
                        .zip(lane_vars_b[k].iter().zip(&lane_sums_b[k]))
                    {
                        let top_f32 = b.i32_to_f32(sa);
                        let prev_a = b.load_var_f32(va);
                        let next_a = b.fma(top_f32, d_a, prev_a);
                        b.store_var(va, next_a);
                        let bot_f32 = b.i32_to_f32(sb);
                        let prev_b = b.load_var_f32(vb);
                        let next_b = b.fma(bot_f32, d_b, prev_b);
                        b.store_var(vb, next_b);
                    }
                } else {
                    let top_sum_f32 = b.i32_to_f32(isums_a[k]);
                    let scaled_a = b.fmul_nc(act_scale, top_sum_f32);
                    block_sums_a[k] = b.fadd_nc(block_sums_a[k], scaled_a);
                    let bot_sum_f32 = b.i32_to_f32(isums_b[k]);
                    let scaled_b = b.fmul_nc(act_scale, bot_sum_f32);
                    block_sums_b[k] = b.fadd_nc(block_sums_b[k], scaled_b);
                }
            }
        }
    }

    if !pinned_4lane {
        for k in 0_usize..4 {
            let prev_a = b.load_var_f32(lane_vars_a[k][0]);
            let contrib_a = b.fmul_nc(w_scale_a, block_sums_a[k]);
            let next_a = b.fadd_nc(prev_a, contrib_a);
            b.store_var(lane_vars_a[k][0], next_a);
            let prev_b = b.load_var_f32(lane_vars_b[k][0]);
            let contrib_b = b.fmul_nc(w_scale_b, block_sums_b[k]);
            let next_b = b.fadd_nc(prev_b, contrib_b);
            b.store_var(lane_vars_b[k][0], next_b);
        }
    }
}

/// Emits 2-row/thread `128x32` double-buffered scalar `u32` shared-weight `PTQ1_0` × `Q8_0` prefill GEMM (`(64, 8, 1)`).
///
/// Dispatch grid: `(tokens.div_ceil(32), rows.div_ceil(128), 1)`.
/// Uses `smem_w[2 * 896]` (`u32`, `7,168 B` workgroup shared memory) staging two consecutive
/// 64-row groups (`112 uvec4` each) per K-block and reusing every activation `uvec4` load across
/// both row groups with 1 barrier per K-block.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Builds the double-buffered 128x32 scalar-LDS PTQ1_0 x Q8_0 prefill GEMM SPIR-V module."
)]
pub fn ptq1_q8_0_gemm_32tok_128x32_coalesced(use_sdot: bool, pinned_4lane: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_w = b.workgroup_u32_array(2 * 896);
    let ids = setup_ntok_128_workgroup_with_stride(&mut b, push_var, 112);

    b.emit_if(ids.wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let mk_vars = |b: &mut ShaderBuilder| -> [[u32; 4]; 4] {
            if pinned_4lane {
                std::array::from_fn(|_| {
                    [
                        b.local_f32_var(),
                        b.local_f32_var(),
                        b.local_f32_var(),
                        b.local_f32_var(),
                    ]
                })
            } else {
                std::array::from_fn(|_| {
                    let v = b.local_f32_var();
                    [v, v, v, v]
                })
            }
        };
        let lane_vars_a = mk_vars(b);
        let lane_vars_b = mk_vars(b);
        let init_count = if pinned_4lane { 4 } else { 1 };
        for row_vars in lane_vars_a.iter().chain(&lane_vars_b) {
            for &var in &row_vars[..init_count] {
                b.store_var(var, f_zero);
            }
        }

        let w_pre = b.local_uvec4_var();
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c4 = b.const_u32(4);
        let c112 = b.const_u32(112);
        let c224 = b.const_u32(224);
        let c448 = b.const_u32(448);
        let c896 = b.const_u32(896);
        let act_blk_vecs_c = b.const_u32(12);

        let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
        let tok_act_vec_bases =
            clamp_n_token_bases_from_tks(b, ids.tks, ids.tokens, act_vecs_per_token);

        let in_a = b.u_lt(ids.tid, c112);
        let in_224 = b.u_lt(ids.tid, c224);
        let is_b = b.u_ge(ids.tid, c112);
        let b_allowed = b.logical_or(in_a, ids.has_rg_b);
        let load_ok = b.logical_and(in_224, b_allowed);
        let tid_sub_112 = b.usub(ids.tid, c112);
        let local_vec = b.select(b.u32_t, is_b, tid_sub_112, ids.tid);
        let src_rg_base = b.select(b.u32_t, is_b, ids.rg_b_vec_base, ids.rg_a_vec_base);
        let has_tokens = b.u_lt(ids.tks[0], ids.tokens);
        let computes = b.logical_and(has_tokens, ids.row_a_ok);
        let b_u32_offset = b.select(b.u32_t, ids.has_rg_b, c448, c0);
        let has_any_blk = b.u_lt(c0, ids.blocks_per_row);
        let tid_u32_base = b.umul(ids.tid, c4);

        let store_unpacked = |b: &mut ShaderBuilder, dst_base: u32, vec: u32| {
            let base = b.uadd(dst_base, tid_u32_base);
            for comp in 0_u32..4 {
                let word = b.composite_extract(b.u32_t, vec, comp);
                let idx = if comp == 0 {
                    base
                } else {
                    let off = b.const_u32(comp);
                    b.uadd(base, off)
                };
                b.store_wg_u32(smem_w, idx, word);
            }
        };

        b.emit_if(has_any_blk, |b| {
            b.emit_if(load_ok, |b| {
                let g_idx = b.uadd(src_rg_base, local_vec);
                let vec = b.load_sb_uvec4(weights_buf, g_idx);
                store_unpacked(b, c0, vec);
            });
            b.workgroup_barrier();

            b.emit_for_range(c0, ids.blocks_per_row, c1, |b, blk| {
                let cur_buf = b.uand(blk, c1);
                let next_buf = b.uxor(cur_buf, c1);
                let next_blk = b.uadd(blk, c1);
                let has_next = b.u_lt(next_blk, ids.blocks_per_row);

                b.emit_if(has_next, |b| {
                    b.emit_if(load_ok, |b| {
                        let next_vec_off = b.umul(next_blk, c112);
                        let next_rg_base = b.uadd(src_rg_base, next_vec_off);
                        let g_idx = b.uadd(next_rg_base, local_vec);
                        let vec = b.load_sb_uvec4(weights_buf, g_idx);
                        b.store_var(w_pre, vec);
                    });
                });

                b.emit_if(computes, |b| {
                    let w_a = b.umul(cur_buf, c896);
                    let w_b = b.uadd(w_a, b_u32_offset);
                    let act_vec_off = b.umul(blk, act_blk_vecs_c);
                    let act_blk_vec_bases = tok_act_vec_bases.map(|base| b.uadd(base, act_vec_off));
                    emit_ptq1_q8_0_128x32_block(
                        b,
                        smem_w,
                        act_buf,
                        [w_a, w_b],
                        ids.lane,
                        act_blk_vec_bases,
                        use_sdot,
                        pinned_4lane,
                        &lane_vars_a,
                        &lane_vars_b,
                    );
                });

                b.emit_if(has_next, |b| {
                    b.emit_if(load_ok, |b| {
                        let w_next_base = b.umul(next_buf, c896);
                        let vec = b.load_var_uvec4(w_pre);
                        store_unpacked(b, w_next_base, vec);
                    });
                    b.workgroup_barrier();
                });
            });
        });

        store_ntok_128_outputs(b, out_buf, None, &ids, |b, tok_idx| {
            (
                finalize_ptq1_lane_vars(b, &lane_vars_a[tok_idx], pinned_4lane),
                finalize_ptq1_lane_vars(b, &lane_vars_b[tok_idx], pinned_4lane),
            )
        });
    });

    b.finish_with_local_size([64, 8, 1])
}

struct SplitKGemvIds {
    lane: u32,
    wy: u32,
    rg: u32,
    row: u32,
    token: u32,
    rows: u32,
    blocks_per_row: u32,
    act_words_per_token: u32,
    row_ok: u32,
    wg_ok: u32,
}

fn setup_splitk_gemv(b: &mut ShaderBuilder, push_var: u32) -> SplitKGemvIds {
    let wid = b.workgroup_id();
    let lid = b.local_invocation_id();
    let rg = b.load_input_component(wid, 0);
    let token = b.load_input_component(wid, 1);
    let lane = b.load_input_component(lid, 0);
    let wy = b.load_input_component(lid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c64 = b.const_u32(64);
    let rg_start = b.umul(rg, c64);
    let row = b.uadd(rg_start, lane);
    let rg_ok = b.u_lt(rg_start, rows);
    let tok_ok = b.u_lt(token, tokens);
    let wg_ok = b.logical_and(rg_ok, tok_ok);
    let row_ok = b.u_lt(row, rows);

    SplitKGemvIds {
        lane,
        wy,
        rg,
        row,
        token,
        rows,
        blocks_per_row,
        act_words_per_token,
        row_ok,
        wg_ok,
    }
}

fn finalize_splitk_store(
    b: &mut ShaderBuilder,
    smem_acc: u32,
    out_buf: u32,
    res_buf: Option<u32>,
    ids: &SplitKGemvIds,
    partial_val: u32,
) {
    let c0 = b.const_u32(0);
    let c64 = b.const_u32(64);
    let c128 = b.const_u32(128);
    let c192 = b.const_u32(192);

    let wy64 = b.umul(ids.wy, c64);
    let smem_idx = b.uadd(wy64, ids.lane);
    let partial_bits = b.bitcast(b.u32_t, partial_val);
    b.store_wg_u32(smem_acc, smem_idx, partial_bits);
    b.workgroup_barrier();

    let is_wy0 = b.u_eq(ids.wy, c0);
    let write_ok = b.logical_and(is_wy0, ids.row_ok);
    b.emit_if(write_ok, |b| {
        let s0_bits = b.load_wg_u32(smem_acc, ids.lane);
        let s0 = b.bitcast(b.f32_t, s0_bits);
        let idx1 = b.uadd(c64, ids.lane);
        let s1_bits = b.load_wg_u32(smem_acc, idx1);
        let s1 = b.bitcast(b.f32_t, s1_bits);
        let idx2 = b.uadd(c128, ids.lane);
        let s2_bits = b.load_wg_u32(smem_acc, idx2);
        let s2 = b.bitcast(b.f32_t, s2_bits);
        let idx3 = b.uadd(c192, ids.lane);
        let s3_bits = b.load_wg_u32(smem_acc, idx3);
        let s3 = b.bitcast(b.f32_t, s3_bits);
        let s01 = b.fadd_nc(s0, s1);
        let s23 = b.fadd_nc(s2, s3);
        let total = b.fadd_nc(s01, s23);
        let tok_out = b.umul(ids.token, ids.rows);
        let out_idx = b.uadd(tok_out, ids.row);
        store_maybe_residual_f32(b, out_buf, res_buf, out_idx, total);
    });
}

fn finalize_splitk_gate_up_swiglu_store(
    b: &mut ShaderBuilder,
    smem_acc: u32,
    out_buf: u32,
    ids: &SplitKGemvIds,
    gate_partial: u32,
    up_partial: u32,
    pinned_swiglu: bool,
) {
    let c0 = b.const_u32(0);
    let c64 = b.const_u32(64);
    let c256 = b.const_u32(256);

    let wy64 = b.umul(ids.wy, c64);
    let gate_smem_idx = b.uadd(wy64, ids.lane);
    let up_smem_idx = b.uadd(gate_smem_idx, c256);
    let gate_bits = b.bitcast(b.u32_t, gate_partial);
    let up_bits = b.bitcast(b.u32_t, up_partial);
    b.store_wg_u32(smem_acc, gate_smem_idx, gate_bits);
    b.store_wg_u32(smem_acc, up_smem_idx, up_bits);
    b.workgroup_barrier();

    let is_wy0 = b.u_eq(ids.wy, c0);
    let write_ok = b.logical_and(is_wy0, ids.row_ok);
    b.emit_if(write_ok, |b| {
        let reduce_four = |b: &mut ShaderBuilder, base: u32| -> u32 {
            let mut vals = [0_u32; 4];
            for (s, slot) in vals.iter_mut().enumerate() {
                let off = base + u32::try_from(s).unwrap_or(0) * 64;
                let idx = if off == 0 {
                    ids.lane
                } else {
                    let off_c = b.const_u32(off);
                    b.uadd(off_c, ids.lane)
                };
                let bits = b.load_wg_u32(smem_acc, idx);
                *slot = b.bitcast(b.f32_t, bits);
            }
            let s01 = b.fadd_nc(vals[0], vals[1]);
            let s23 = b.fadd_nc(vals[2], vals[3]);
            b.fadd_nc(s01, s23)
        };
        let gate_total = reduce_four(b, 0);
        let up_total = reduce_four(b, 256);
        let res = emit_silu_mul(b, gate_total, up_total, pinned_swiglu);
        let tok_out = b.umul(ids.token, ids.rows);
        let out_idx = b.uadd(tok_out, ids.row);
        b.store_sb_f32(out_buf, out_idx, res);
    });
}

/// Emits intra-workgroup 4-way Split-K coalesced `PQ2_0` × 4-plane `Q8_K` GEMV (`(64, 4, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens, 1)`.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gemv_splitk(use_sdot: bool, fused: bool, has_residual: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let res_buf = has_residual.then(|| b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly));

    let smem_acc = b.workgroup_u32_array(256);
    let ids = setup_splitk_gemv(&mut b, push_var);

    b.emit_if(ids.wg_ok, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        b.emit_if(ids.row_ok, |b| {
            let c2 = b.const_u32(2);
            let c136 = b.const_u32(136);

            let coords = coalesced_544_lane_coords(b, ids.lane);
            let rg_tiles = b.umul(ids.rg, ids.blocks_per_row);
            let rg_vec_base = b.umul(rg_tiles, c136);
            let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
            let tok_act_vec_base = b.umul(ids.token, act_vecs_per_token);

            emit_2x_k_loop(
                b,
                ids.wy,
                ids.blocks_per_row,
                4,
                |b, blk| load_pq2_weight_block(b, weights_buf, rg_vec_base, &coords, blk),
                |b, w| {
                    eval_pq2_q8k_uvec4_blocks(
                        b,
                        act_buf,
                        tok_act_vec_base,
                        w.blk,
                        [w],
                        [acc_var],
                        use_sdot,
                        fused,
                    );
                },
            );
        });

        let partial = b.load_var_f32(acc_var);
        finalize_splitk_store(b, smem_acc, out_buf, res_buf, &ids, partial);
    });

    b.finish_with_local_size([64, 4, 1])
}

/// Emits intra-workgroup 4-way Split-K coalesced `PQ2_0` × `Q8_0` GEMV (`(64, 4, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens, 1)`.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gemv_splitk(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_acc = b.workgroup_u32_array(256);
    let ids = setup_splitk_gemv(&mut b, push_var);

    b.emit_if(ids.wg_ok, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        b.emit_if(ids.row_ok, |b| {
            let c2 = b.const_u32(2);
            let c136 = b.const_u32(136);

            let coords = coalesced_544_lane_coords(b, ids.lane);
            let rg_tiles = b.umul(ids.rg, ids.blocks_per_row);
            let rg_vec_base = b.umul(rg_tiles, c136);
            let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
            let tok_act_vec_base = b.umul(ids.token, act_vecs_per_token);

            emit_2x_k_loop(
                b,
                ids.wy,
                ids.blocks_per_row,
                4,
                |b, blk| load_pq2_weight_block(b, weights_buf, rg_vec_base, &coords, blk),
                |b, w| {
                    eval_pq2_q8_0_uvec4_blocks(
                        b,
                        act_buf,
                        tok_act_vec_base,
                        w.blk,
                        [w],
                        [acc_var],
                        use_sdot,
                    );
                },
            );
        });

        let partial = b.load_var_f32(acc_var);
        finalize_splitk_store(b, smem_acc, out_buf, None, &ids, partial);
    });

    b.finish_with_local_size([64, 4, 1])
}

/// Emits intra-workgroup 4-way Split-K coalesced `Q8_0` × `Q8_0` GEMV (`(64, 4, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens, 1)`.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn q8_0_q8_0_gemv_splitk(use_sdot: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_acc = b.workgroup_u32_array(256);
    let ids = setup_splitk_gemv(&mut b, push_var);

    b.emit_if(ids.wg_ok, |b| {
        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        b.emit_if(ids.row_ok, |b| {
            let c2 = b.const_u32(2);
            let c136 = b.const_u32(136);

            let coords = coalesced_544_lane_coords(b, ids.lane);
            let rg_tiles = b.umul(ids.rg, ids.blocks_per_row);
            let rg_vec_base = b.umul(rg_tiles, c136);
            let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
            let tok_act_vec_base = b.umul(ids.token, act_vecs_per_token);

            emit_2x_k_loop(
                b,
                ids.wy,
                ids.blocks_per_row,
                4,
                |b, blk| load_q8_0_uvec4_weight_block(b, weights_buf, rg_vec_base, &coords, blk),
                |b, weights| {
                    let contrib = eval_q8_0_uvec4_block_on_demand(
                        b,
                        act_buf,
                        tok_act_vec_base,
                        &weights,
                        use_sdot,
                    );
                    let prev = b.load_var_f32(acc_var);
                    let next = b.fadd_nc(prev, contrib);
                    b.store_var(acc_var, next);
                },
            );
        });

        let partial = b.load_var_f32(acc_var);
        finalize_splitk_store(b, smem_acc, out_buf, None, &ids, partial);
    });

    b.finish_with_local_size([64, 4, 1])
}

/// Emits intra-workgroup 4-way Split-K coalesced `PTQ1_0` × `Q8_0` GEMV (`(64, 4, 1)`).
///
/// Dispatch grid: `(rows.div_ceil(64), tokens, 1)`.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8_0_gemv_splitk(use_sdot: bool, pinned_4lane: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_acc = b.workgroup_u32_array(256);
    let ids = setup_splitk_gemv(&mut b, push_var);

    b.emit_if(ids.wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let lane_vars = if pinned_4lane {
            [
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
            ]
        } else {
            let v = b.local_f32_var();
            [v, v, v, v]
        };
        let init_count = if pinned_4lane { 4 } else { 1 };
        for &var in &lane_vars[..init_count] {
            b.store_var(var, f_zero);
        }

        b.emit_if(ids.row_ok, |b| {
            let c2 = b.const_u32(2);
            let c448 = b.const_u32(448);

            let rg_tiles = b.umul(ids.rg, ids.blocks_per_row);
            let rg_base = b.umul(rg_tiles, c448);
            let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
            let tok_act_vec_base = b.umul(ids.token, act_vecs_per_token);

            emit_2x_k_loop(
                b,
                ids.wy,
                ids.blocks_per_row,
                4,
                |b, blk| load_ptq1_uvec4_gemv_weight_block(b, weights_buf, rg_base, ids.lane, blk),
                |b, w| {
                    eval_ptq1_q8_0_uvec4_gemv_block(
                        b,
                        act_buf,
                        tok_act_vec_base,
                        w.blk,
                        &w.w_words,
                        use_sdot,
                        pinned_4lane,
                        &lane_vars,
                    );
                },
            );
        });

        let partial = finalize_ptq1_lane_vars(b, &lane_vars, pinned_4lane);
        finalize_splitk_store(b, smem_acc, out_buf, None, &ids, partial);
    });

    b.finish_with_local_size([64, 4, 1])
}

fn q8k_signed_abs_max_shared(
    b: &mut ShaderBuilder,
    smem_val: Option<u32>,
    smem_idx: Option<u32>,
    lid: u32,
    local_best: u32,
    local_idx: u32,
) -> u32 {
    let c0 = b.const_u32(0);
    if b.uses_subgroup_shuffle() {
        let mut cur_val = local_best;
        let mut cur_idx = local_idx;
        for mask in [32_u32, 16, 8, 4, 2, 1] {
            let oth_val = b.subgroup_shuffle_xor(b.f32_t, cur_val, mask);
            let oth_idx = b.subgroup_shuffle_xor(b.u32_t, cur_idx, mask);
            let abs_c = b.f_abs(cur_val);
            let abs_o = b.f_abs(oth_val);
            let abs_gt = b.f_gt(abs_o, abs_c);
            let abs_eq = b.f_eq(abs_o, abs_c);
            let idx_lt = b.u_lt(oth_idx, cur_idx);
            let eq_earlier = b.logical_and(abs_eq, idx_lt);
            let take_oth = b.logical_or(abs_gt, eq_earlier);
            cur_val = b.select(b.f32_t, take_oth, oth_val, cur_val);
            cur_idx = b.select(b.u32_t, take_oth, oth_idx, cur_idx);
        }
        return b.subgroup_shuffle(b.f32_t, cur_val, c0);
    }

    let smem_val = smem_val.unwrap_or(0);
    let smem_idx = smem_idx.unwrap_or(0);
    let best_bits = b.bitcast(b.u32_t, local_best);
    b.store_wg_u32(smem_val, lid, best_bits);
    b.store_wg_u32(smem_idx, lid, local_idx);
    b.workgroup_barrier();

    for stride in [32_u32, 16, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(lid, sc);
        b.emit_if(active, |b| {
            let oth_slot = b.uadd(lid, sc);
            let cur_bits = b.load_wg_u32(smem_val, lid);
            let oth_bits = b.load_wg_u32(smem_val, oth_slot);
            let cur_idx = b.load_wg_u32(smem_idx, lid);
            let oth_idx = b.load_wg_u32(smem_idx, oth_slot);
            let cur_f = b.bitcast(b.f32_t, cur_bits);
            let oth_f = b.bitcast(b.f32_t, oth_bits);
            let abs_c = b.f_abs(cur_f);
            let abs_o = b.f_abs(oth_f);
            let abs_gt = b.f_gt(abs_o, abs_c);
            let abs_eq = b.f_eq(abs_o, abs_c);
            let idx_lt = b.u_lt(oth_idx, cur_idx);
            let eq_earlier = b.logical_and(abs_eq, idx_lt);
            let take_oth = b.logical_or(abs_gt, eq_earlier);
            let chosen_val = b.select(b.u32_t, take_oth, oth_bits, cur_bits);
            let chosen_idx = b.select(b.u32_t, take_oth, oth_idx, cur_idx);
            b.store_wg_u32(smem_val, lid, chosen_val);
            b.store_wg_u32(smem_idx, lid, chosen_idx);
        });
        b.workgroup_barrier();
    }

    let max_u32 = b.load_wg_u32(smem_val, c0);
    b.workgroup_barrier();
    b.bitcast(b.f32_t, max_u32)
}

fn veltkamp_split(b: &mut ShaderBuilder, x: u32) -> (u32, u32) {
    let split_c = b.const_f32(4097.0);
    let t = b.fmul_nc(x, split_c);
    let hi_diff = b.fsub_nc(t, x);
    let hi = b.fsub_nc(t, hi_diff);
    let lo = b.fsub_nc(x, hi);
    (hi, lo)
}

fn exact_fdiv_dekker(b: &mut ShaderBuilder, numer: u32, denom: u32) -> u32 {
    let q0 = b.fdiv(numer, denom);
    let (d_hi, d_lo) = veltkamp_split(b, denom);
    let (q_hi, q_lo) = veltkamp_split(b, q0);
    let p_sum = b.fmul_nc(denom, q0);
    let term_hh = b.fmul_nc(d_hi, q_hi);
    let diag_dhi_qlo = b.fmul_nc(d_hi, q_lo);
    let diag_dlo_qhi = b.fmul_nc(d_lo, q_hi);
    let tail_ll = b.fmul_nc(d_lo, q_lo);
    let e0 = b.fsub_nc(term_hh, p_sum);
    let e1 = b.fadd_nc(e0, diag_dhi_qlo);
    let e2 = b.fadd_nc(e1, diag_dlo_qhi);
    let err = b.fadd_nc(e2, tail_ll);
    let diff = b.fsub_nc(numer, p_sum);
    let rem = b.fsub_nc(diff, err);
    let delta = b.fdiv(rem, denom);
    b.fadd_nc(q0, delta)
}

fn q8k_scale_from_max(b: &mut ShaderBuilder, maximum: u32) -> (u32, u32, u32) {
    let abs_max = b.f_abs(maximum);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let neg_127 = b.const_f32(-127.0);
    let is_zero = b.f_eq(abs_max, f_zero);
    let safe_max = b.select(b.f32_t, is_zero, f_one, maximum);
    let inv_candidate = exact_fdiv_dekker(b, neg_127, safe_max);
    let iscale = b.select(b.f32_t, is_zero, f_zero, inv_candidate);
    let safe_iscale = b.select(b.f32_t, is_zero, f_one, iscale);
    let unit_scale = exact_fdiv_dekker(b, f_one, safe_iscale);
    let scale = b.select(b.f32_t, is_zero, f_zero, unit_scale);
    (is_zero, iscale, scale)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Maintains clean SPIR-V emission separation for 128-element half-sum header reduction."
)]
fn reduce_and_store_q8k_header(
    b: &mut ShaderBuilder,
    smem: Option<u32>,
    lid: u32,
    word_in_sub: u32,
    qs: [u32; 4],
    out_buf: u32,
    out_blk_base: u32,
    scale: u32,
) {
    reduce_and_store_q8k_header_with_mask(
        b,
        smem,
        None,
        lid,
        word_in_sub,
        qs,
        out_buf,
        out_blk_base,
        scale,
        None,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Supports optional smem_base and active mask for single- and dual-wave Hadamard1024 header writes."
)]
fn reduce_and_store_q8k_header_with_mask(
    b: &mut ShaderBuilder,
    smem: Option<u32>,
    smem_base: Option<u32>,
    lid: u32,
    word_in_sub: u32,
    qs: [u32; 4],
    out_buf: u32,
    out_blk_base: u32,
    scale: u32,
    write_active: Option<u32>,
) {
    let q01 = b.iadd(qs[0], qs[1]);
    let q23 = b.iadd(qs[2], qs[3]);
    let sum4 = b.iadd(q01, q23);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);

    if b.uses_subgroup_shuffle() {
        let mut sum_i = sum4;
        for mask in [16_u32, 8, 4, 2, 1] {
            let oth_i = b.subgroup_shuffle_xor(b.i32_t, sum_i, mask);
            sum_i = b.iadd(sum_i, oth_i);
        }
        let is_sub_head = b.u_eq(word_in_sub, c0);
        let do_write = write_active.map_or(is_sub_head, |wa| b.logical_and(wa, is_sub_head));
        b.emit_if(do_write, |b| {
            let scale_bits = b.bitcast(b.u32_t, scale);
            b.store_sb_u32(out_buf, out_blk_base, scale_bits);
            let hsum_u = b.bitcast(b.u32_t, sum_i);
            let hsum_dst = b.uadd(out_blk_base, c1);
            b.store_sb_u32(out_buf, hsum_dst, hsum_u);
            let pad0_dst = b.uadd(out_blk_base, c2);
            let pad1_dst = b.uadd(out_blk_base, c3);
            b.store_sb_u32(out_buf, pad0_dst, c0);
            b.store_sb_u32(out_buf, pad1_dst, c0);
        });
        return;
    }

    let smem = smem.unwrap_or(0);
    let smem_slot = smem_base.map_or(lid, |sb| b.uadd(sb, lid));
    let sum4_u32 = b.bitcast(b.u32_t, sum4);
    b.store_wg_u32(smem, smem_slot, sum4_u32);
    b.workgroup_barrier();

    for stride in [16_u32, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(word_in_sub, sc);
        b.emit_if(active, |b| {
            let oth_slot = b.uadd(smem_slot, sc);
            let cur_u = b.load_wg_u32(smem, smem_slot);
            let oth_u = b.load_wg_u32(smem, oth_slot);
            let cur_i = b.bitcast(b.i32_t, cur_u);
            let oth_i = b.bitcast(b.i32_t, oth_u);
            let sum_i = b.iadd(cur_i, oth_i);
            let sum_u = b.bitcast(b.u32_t, sum_i);
            b.store_wg_u32(smem, smem_slot, sum_u);
        });
        b.workgroup_barrier();
    }

    let is_sub_head = b.u_eq(word_in_sub, c0);
    let do_write = write_active.map_or(is_sub_head, |wa| b.logical_and(wa, is_sub_head));
    b.emit_if(do_write, |b| {
        let scale_bits = b.bitcast(b.u32_t, scale);
        b.store_sb_u32(out_buf, out_blk_base, scale_bits);
        let hsum_u = b.load_wg_u32(smem, smem_slot);
        let hsum_dst = b.uadd(out_blk_base, c1);
        b.store_sb_u32(out_buf, hsum_dst, hsum_u);
        let pad0_dst = b.uadd(out_blk_base, c2);
        let pad1_dst = b.uadd(out_blk_base, c3);
        b.store_sb_u32(out_buf, pad0_dst, c0);
        b.store_sb_u32(out_buf, pad1_dst, c0);
    });
}

fn quantize_one_q8k_lane(
    b: &mut ShaderBuilder,
    val: u32,
    iscale: u32,
    is_zero: u32,
    pinned: bool,
) -> u32 {
    let magic = b.const_f32(12_582_912.0);
    let mask_mant = b.const_u32(0x007F_FFFF);
    let bias = b.const_i32(0x0040_0000);
    let max_code = b.const_i32(127);
    let min_code = b.const_i32(if pinned { -128 } else { -127 });
    let zero_i = b.const_i32(0);

    let rounded = if pinned {
        b.fma(iscale, val, magic)
    } else {
        let prod = b.fmul_nc(val, iscale);
        b.fadd_nc(prod, magic)
    };
    let r_bits = b.bitcast(b.u32_t, rounded);
    let mant = b.uand(r_bits, mask_mant);
    let mant_i = b.bitcast(b.i32_t, mant);
    let raw_q = b.isub(mant_i, bias);
    let q_lo = b.s_max(raw_q, min_code);
    let q_clamped = b.s_min(q_lo, max_code);
    b.select(b.i32_t, is_zero, zero_i, q_clamped)
}

fn pack_four_i8_to_u32(b: &mut ShaderBuilder, qs: [u32; 4]) -> u32 {
    let m_ff = b.const_u32(0xFF);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let mut bytes = [0_u32; 4];
    for (i, &q) in qs.iter().enumerate() {
        let bits = b.bitcast(b.u32_t, q);
        bytes[i] = b.uand(bits, m_ff);
    }
    let s1 = b.ushl(bytes[1], c8);
    let s2 = b.ushl(bytes[2], c16);
    let s3 = b.ushl(bytes[3], c24);
    let p01 = b.uor(bytes[0], s1);
    let p23 = b.uor(s2, s3);
    b.uor(p01, p23)
}

/// Emits pure SPIR-V 1.6 `F32 -> 4-plane Q8_K` quantizer matching CPU `q8k_block` bit-for-bit.
///
/// Bindings: `0` read-only `input` (`f32`, `tokens * cols`), `1` writable `q8k_4plane` (`u32`,
/// `tokens * (cols / 128) * 34`).
/// Push constants (`2 Ã— u32`): `[cols, tokens]`. Dispatch: `(cols / 256, tokens, 1)`.
#[must_use]
pub fn quantize_f32_to_q8k_4plane(pinned: bool) -> Vec<u32> {
    quantize_f32_to_q8k_4plane_with_subgroup(pinned, false)
}

/// Emits `F32 -> 4-plane Q8_K` quantizer SPIR-V 1.6 words with optional wave64 subgroup shuffle reductions.
#[must_use]
pub fn quantize_f32_to_q8k_4plane_with_subgroup(
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);
    let (smem, smem_idx) = if use_subgroup_shuffle {
        (None, None)
    } else {
        (
            Some(b.workgroup_u32_array(WORKGROUP_X)),
            Some(b.workgroup_u32_array(WORKGROUP_X)),
        )
    };

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk256 = b.load_input_component(wid_vec, 0);
    let tok = b.load_input_component(wid_vec, 1);
    let cols = b.load_push(push_var, 0);

    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c5 = b.const_u32(5);
    let c7 = b.const_u32(7);
    let c8 = b.const_u32(8);
    let c12 = b.const_u32(12);
    let c31 = b.const_u32(31);
    let c36 = b.const_u32(36);
    let sub_blk = b.ushr(lid, c5);
    let word_in_sub = b.uand(lid, c31);
    let word_j = b.ushr(word_in_sub, c2);
    let digit = b.uand(word_in_sub, c3);
    let sub_off = b.ushl(sub_blk, c7);
    let word_off = b.ushl(word_j, c4);
    let base_sw = b.uadd(sub_off, word_off);
    let elem_local = b.uadd(base_sw, digit);

    let tok_in_base = b.umul(tok, cols);
    let blk_in_off = b.const_u32(256);
    let blk_in_base = b.umul(blk256, blk_in_off);
    let in_blk_base = b.uadd(tok_in_base, blk_in_base);
    let e0 = b.uadd(in_blk_base, elem_local);
    let e1 = b.uadd(e0, c4);
    let e2 = b.uadd(e0, c8);
    let e3 = b.uadd(e0, c12);

    let v0 = b.load_sb_f32(in_buf, e0);
    let v1 = b.load_sb_f32(in_buf, e1);
    let v2 = b.load_sb_f32(in_buf, e2);
    let v3 = b.load_sb_f32(in_buf, e3);

    let mut best_val = v0;
    let mut best_idx = elem_local;
    for (candidate, cand_off) in [(v1, c4), (v2, c8), (v3, c12)] {
        let abs_b = b.f_abs(best_val);
        let abs_c = b.f_abs(candidate);
        let gt = b.f_gt(abs_c, abs_b);
        best_val = b.select(b.f32_t, gt, candidate, best_val);
        let cand_idx = b.uadd(elem_local, cand_off);
        best_idx = b.select(b.u32_t, gt, cand_idx, best_idx);
    }

    let maximum = q8k_signed_abs_max_shared(&mut b, smem, smem_idx, lid, best_val, best_idx);
    let (is_zero, iscale, scale) = q8k_scale_from_max(&mut b, maximum);

    let q0 = quantize_one_q8k_lane(&mut b, v0, iscale, is_zero, pinned);
    let q1 = quantize_one_q8k_lane(&mut b, v1, iscale, is_zero, pinned);
    let q2 = quantize_one_q8k_lane(&mut b, v2, iscale, is_zero, pinned);
    let q3 = quantize_one_q8k_lane(&mut b, v3, iscale, is_zero, pinned);

    let packed = pack_four_i8_to_u32(&mut b, [q0, q1, q2, q3]);

    let blocks128_per_tok = b.ushr(cols, c7);
    let tok_blk128_off = b.umul(tok, blocks128_per_tok);
    let blk128_hi = b.ushl(blk256, c1);
    let blk128_in_tok = b.uadd(blk128_hi, sub_blk);
    let blk128_idx = b.uadd(tok_blk128_off, blk128_in_tok);
    let out_blk_base = b.umul(blk128_idx, c36);
    let plane_dst_off = b.uadd(c4, word_in_sub);
    let plane_dst = b.uadd(out_blk_base, plane_dst_off);
    b.store_sb_u32(out_buf, plane_dst, packed);

    reduce_and_store_q8k_header(
        &mut b,
        smem,
        lid,
        word_in_sub,
        [q0, q1, q2, q3],
        out_buf,
        out_blk_base,
        scale,
    );

    b.finish()
}

/// Emits batched multi-token `F32 -> 4-plane Q8_K` quantizer SPIR-V 1.6 words (`[T, cols]`).
///
/// Bindings: `0` read-only `input` (`f32`, `tokens * cols`), `1` writable `q8k_4plane` (`u32`,
/// `tokens * (cols / 128) * 34`).
/// Push constants (`2 × u32`): `[cols, tokens]`. Dispatch: `(cols / 256, tokens, 1)`.
#[must_use]
pub fn quantize_f32_to_q8k_4plane_batched(pinned: bool) -> Vec<u32> {
    quantize_f32_to_q8k_4plane(pinned)
}

const HADAMARD_1024_WG_X: u32 = 256;

#[derive(Clone, Copy)]
enum Hadamard1024Input {
    Direct {
        in_buf: u32,
        use_permute: u32,
        num_k_heads: u32,
        repetitions: u32,
        head_dim: u32,
    },
    Swiglu {
        gate_buf: u32,
        up_buf: u32,
        mid_buf: u32,
        write_mid: u32,
        pinned: bool,
    },
    MulSigmoid {
        vals_buf: u32,
        gate_buf: u32,
        mid_buf: u32,
        write_mid: u32,
        pinned: bool,
    },
}

fn emit_hadamard1024_smem_stages(
    b: &mut ShaderBuilder,
    smem: u32,
    smem_base: Option<u32>,
    lid: u32,
    start_half: u32,
) {
    let c1 = b.const_u32(1);
    let c256 = b.const_u32(HADAMARD_1024_WG_X);
    let c1024 = b.const_u32(1024);
    let half_var = b.local_u32_var();
    b.store_var(half_var, start_half);
    b.emit_while(
        |b| {
            let h = b.load_var_u32(half_var);
            b.u_lt(h, c1024)
        },
        |b| {
            let half = b.load_var_u32(half_var);
            let mask = b.usub(half, c1);
            let p1 = b.uadd(lid, c256);
            for p_idx in [lid, p1] {
                let lo = b.uand(p_idx, mask);
                let bp = b.usub(p_idx, lo);
                let hi = b.ushl(bp, c1);
                let left = b.uor(hi, lo);
                let right = b.uor(left, half);
                let s_left = smem_base.map_or(left, |sb| b.uadd(sb, left));
                let s_right = smem_base.map_or(right, |sb| b.uadd(sb, right));
                let l_bits = b.load_wg_u32(smem, s_left);
                let r_bits = b.load_wg_u32(smem, s_right);
                let l_val = b.bitcast(b.f32_t, l_bits);
                let r_val = b.bitcast(b.f32_t, r_bits);
                let sum_f = b.fadd_nc(l_val, r_val);
                let diff_f = b.fsub_nc(l_val, r_val);
                let sum_u = b.bitcast(b.u32_t, sum_f);
                let diff_u = b.bitcast(b.u32_t, diff_f);
                b.store_wg_u32(smem, s_left, sum_u);
                b.store_wg_u32(smem, s_right, diff_u);
            }
            b.workgroup_barrier();
            let next_half = b.ushl(half, c1);
            b.store_var(half_var, next_half);
        },
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Maintains clean single-pass SPIR-V emission for vectorized SwiGLU/MulSigmoid/Direct+Permute, vec4 sign scaling, and 2-barrier 1024-point FWHT."
)]
fn emit_fused_basis_hadamard1024_smem_fwht(
    b: &mut ShaderBuilder,
    input: Hadamard1024Input,
    sign_buf: u32,
    smem: u32,
    lid: u32,
    blk1024: u32,
    tok: u32,
    push_var: u32,
) -> (u32, u32) {
    let cols = b.load_push(push_var, 0);
    let norm_bits = b.load_push(push_var, 1);
    let has_signs = b.load_push(push_var, 2);
    let norm = b.bitcast(b.f32_t, norm_bits);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c8 = b.const_u32(8);
    let c1024 = b.const_u32(1024);

    let tok_base = b.umul(tok, cols);
    let vec_cols = b.ushr(cols, c2);
    let tok_vec_base = b.umul(tok, vec_cols);
    let blk1024_base = b.umul(blk1024, c1024);
    let elem_base = b.ushl(lid, c2);
    let dst_pos_base = b.uadd(blk1024_base, elem_base);
    let blk_vec_off = b.ushl(blk1024, c8);
    let dst_vec_base = b.uadd(blk_vec_off, lid);
    let global_vec_idx = b.uadd(tok_vec_base, dst_vec_base);
    let signs_active = b.u_ne(has_signs, c0);

    let write_mid_active = match input {
        Hadamard1024Input::Swiglu { write_mid, .. }
        | Hadamard1024Input::MulSigmoid { write_mid, .. } => b.u_ne(write_mid, c0),
        Hadamard1024Input::Direct { .. } => c0,
    };

    let base_vec = match input {
        Hadamard1024Input::Direct {
            in_buf,
            use_permute,
            num_k_heads,
            repetitions,
            head_dim,
        } => {
            let perm_flag = b.u_ne(use_permute, c0);
            let rep_nz = b.u_ne(repetitions, c0);
            let hd_nz = b.u_ne(head_dim, c0);
            let kh_nz = b.u_ne(num_k_heads, c0);
            let dims_nz = b.logical_and(rep_nz, hd_nz);
            let dims_all = b.logical_and(dims_nz, kh_nz);
            let permute_active = b.logical_and(perm_flag, dims_all);
            let hd_mod4 = b.uand(head_dim, c3);
            let hd_unaligned4 = b.u_ne(hd_mod4, c0);
            let permute_unaligned = b.logical_and(permute_active, hd_unaligned4);
            let raw_vec_var = b.local_vec4_var();
            let src_pos_var = b.local_u32_var();

            let resolve_perm_pos = |b: &mut ShaderBuilder, dst_pos: u32| -> u32 {
                let dst_head = b.udiv(dst_pos, head_dim);
                let dst_head_off = b.umul(dst_head, head_dim);
                let d = b.usub(dst_pos, dst_head_off);
                let key = b.udiv(dst_head, repetitions);
                let key_rep = b.umul(key, repetitions);
                let repeat = b.usub(dst_head, key_rep);
                let rep_k = b.umul(repeat, num_k_heads);
                let src_head = b.uadd(rep_k, key);
                let src_head_off = b.umul(src_head, head_dim);
                b.uadd(src_head_off, d)
            };

            b.emit_if_else(
                permute_unaligned,
                |b| {
                    let scalar_vals = [0_u32, 1, 2, 3].map(|lane| {
                        let lane_c = b.const_u32(lane);
                        let dst_pos = b.uadd(dst_pos_base, lane_c);
                        let src_pos = resolve_perm_pos(b, dst_pos);
                        let global_in_idx = b.uadd(tok_base, src_pos);
                        let vec_idx = b.ushr(global_in_idx, c2);
                        let comp = b.uand(global_in_idx, c3);
                        let loaded = b.load_sb_vec4(in_buf, vec_idx);
                        let comps =
                            [0_u32, 1, 2, 3].map(|c| b.composite_extract(b.f32_t, loaded, c));
                        select_four_f32(b, comp, comps)
                    });
                    let constructed = b.composite_construct(b.vec4f32_t, &scalar_vals);
                    b.store_var(raw_vec_var, constructed);
                },
                |b| {
                    b.store_var(src_pos_var, dst_pos_base);
                    b.emit_if(permute_active, |b| {
                        let src_pos = resolve_perm_pos(b, dst_pos_base);
                        b.store_var(src_pos_var, src_pos);
                    });
                    let resolved_src_base = b.load_var_u32(src_pos_var);
                    let src_vec_off = b.ushr(resolved_src_base, c2);
                    let src_vec_idx = b.uadd(tok_vec_base, src_vec_off);
                    let loaded = b.load_sb_vec4(in_buf, src_vec_idx);
                    b.store_var(raw_vec_var, loaded);
                },
            );
            b.load_var_vec4(raw_vec_var)
        }
        Hadamard1024Input::Swiglu {
            gate_buf,
            up_buf,
            mid_buf,
            pinned,
            ..
        } => {
            let g_vec = b.load_sb_vec4(gate_buf, global_vec_idx);
            let u_vec = b.load_sb_vec4(up_buf, global_vec_idx);
            let out_elems = [0_u32, 1, 2, 3].map(|lane| {
                let g = b.composite_extract(b.f32_t, g_vec, lane);
                let u = b.composite_extract(b.f32_t, u_vec, lane);
                emit_silu_mul(b, g, u, pinned)
            });
            let swiglu_vec = b.composite_construct(b.vec4f32_t, &out_elems);
            b.emit_if(write_mid_active, |b| {
                b.store_sb_vec4(mid_buf, global_vec_idx, swiglu_vec);
            });
            swiglu_vec
        }
        Hadamard1024Input::MulSigmoid {
            vals_buf,
            gate_buf,
            mid_buf,
            pinned,
            ..
        } => {
            let v_vec = b.load_sb_vec4(vals_buf, global_vec_idx);
            let g_vec = b.load_sb_vec4(gate_buf, global_vec_idx);
            let out_elems = [0_u32, 1, 2, 3].map(|lane| {
                let v = b.composite_extract(b.f32_t, v_vec, lane);
                let g = b.composite_extract(b.f32_t, g_vec, lane);
                emit_mul_sigmoid(b, v, g, pinned)
            });
            let mul_sig_vec = b.composite_construct(b.vec4f32_t, &out_elems);
            b.emit_if(write_mid_active, |b| {
                b.store_sb_vec4(mid_buf, global_vec_idx, mul_sig_vec);
            });
            mul_sig_vec
        }
    };

    let val_vec_var = b.local_vec4_var();
    b.store_var(val_vec_var, base_vec);
    b.emit_if(signs_active, |b| {
        let sign_vec = b.load_sb_vec4(sign_buf, dst_vec_base);
        let cur_vec = b.load_var_vec4(val_vec_var);
        let scaled_vec = b.fmul_vec4_nc(cur_vec, sign_vec);
        b.store_var(val_vec_var, scaled_vec);
    });
    let final_vec = b.load_var_vec4(val_vec_var);
    let chunk_vals = [0_u32, 1, 2, 3].map(|lane| b.composite_extract(b.f32_t, final_vec, lane));
    emit_hadamard1024_from_contiguous_chunk_vals(b, smem, None, lid, elem_base, chunk_vals);

    (cols, norm)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Optional smem_base supports single- and dual-wave Hadamard1024 workgroups without duplicating reduction."
)]
fn fused_q8k_subgroup_abs_max_shared(
    b: &mut ShaderBuilder,
    smem: u32,
    smem_base: Option<u32>,
    lid: u32,
    sub_lid: u32,
    q8k_subwg: u32,
    local_best: u32,
    local_idx: u32,
) -> u32 {
    if b.uses_subgroup_shuffle() {
        return q8k_signed_abs_max_shared(b, None, None, lid, local_best, local_idx);
    }
    let c6 = b.const_u32(6);
    let c256 = b.const_u32(HADAMARD_1024_WG_X);
    let best_bits = b.bitcast(b.u32_t, local_best);
    let smem_slot = smem_base.map_or(lid, |sb| b.uadd(sb, lid));
    let idx_slot_base = b.uadd(c256, smem_slot);
    b.store_wg_u32(smem, smem_slot, best_bits);
    b.store_wg_u32(smem, idx_slot_base, local_idx);
    b.workgroup_barrier();

    for stride in [32_u32, 16, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(sub_lid, sc);
        b.emit_if(active, |b| {
            let oth_val_slot = b.uadd(smem_slot, sc);
            let oth_idx_slot = b.uadd(idx_slot_base, sc);
            let cur_bits = b.load_wg_u32(smem, smem_slot);
            let oth_bits = b.load_wg_u32(smem, oth_val_slot);
            let cur_idx = b.load_wg_u32(smem, idx_slot_base);
            let oth_idx = b.load_wg_u32(smem, oth_idx_slot);
            let cur_f = b.bitcast(b.f32_t, cur_bits);
            let oth_f = b.bitcast(b.f32_t, oth_bits);
            let abs_c = b.f_abs(cur_f);
            let abs_o = b.f_abs(oth_f);
            let abs_gt = b.f_gt(abs_o, abs_c);
            let abs_eq = b.f_eq(abs_o, abs_c);
            let idx_lt = b.u_lt(oth_idx, cur_idx);
            let eq_earlier = b.logical_and(abs_eq, idx_lt);
            let take_oth = b.logical_or(abs_gt, eq_earlier);
            let chosen_val = b.select(b.u32_t, take_oth, oth_bits, cur_bits);
            let chosen_idx = b.select(b.u32_t, take_oth, oth_idx, cur_idx);
            b.store_wg_u32(smem, smem_slot, chosen_val);
            b.store_wg_u32(smem, idx_slot_base, chosen_idx);
        });
        b.workgroup_barrier();
    }

    let raw_head = b.ushl(q8k_subwg, c6);
    let group_head = smem_base.map_or(raw_head, |sb| b.uadd(sb, raw_head));
    let max_u32 = b.load_wg_u32(smem, group_head);
    b.workgroup_barrier();
    b.bitcast(b.f32_t, max_u32)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Quantizes four subgroup-partitioned 256-element FWHT blocks to 4-plane `Q8_K` after barrier."
)]
fn emit_fused_q8k_quant_phase(
    b: &mut ShaderBuilder,
    smem: u32,
    smem_base: Option<u32>,
    out_buf: u32,
    lid: u32,
    blk1024: u32,
    tok: u32,
    cols: u32,
    norm: u32,
    pinned: bool,
    write_active: Option<u32>,
) {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c5 = b.const_u32(5);
    let c6 = b.const_u32(6);
    let c7 = b.const_u32(7);
    let c8 = b.const_u32(8);
    let c12 = b.const_u32(12);
    let c31 = b.const_u32(31);
    let c36 = b.const_u32(36);
    let c63 = b.const_u32(63);

    let q8k_subwg = b.ushr(lid, c6);
    let sub_lid = b.uand(lid, c63);
    let sub_blk = b.ushr(sub_lid, c5);
    let word_in_sub = b.uand(sub_lid, c31);
    let word_j = b.ushr(word_in_sub, c2);
    let digit = b.uand(word_in_sub, c3);
    let sub_off = b.ushl(sub_blk, c7);
    let word_off = b.ushl(word_j, c4);
    let base_sw = b.uadd(sub_off, word_off);
    let elem_local = b.uadd(base_sw, digit);

    let subwg_off = b.ushl(q8k_subwg, c8);
    let raw_e0 = b.uadd(subwg_off, elem_local);
    let smem_e0 = smem_base.map_or(raw_e0, |sb| b.uadd(sb, raw_e0));
    let smem_e1 = b.uadd(smem_e0, c4);
    let smem_e2 = b.uadd(smem_e0, c8);
    let smem_e3 = b.uadd(smem_e0, c12);
    let raw0_u = b.load_wg_u32(smem, smem_e0);
    let raw1_u = b.load_wg_u32(smem, smem_e1);
    let raw2_u = b.load_wg_u32(smem, smem_e2);
    let raw3_u = b.load_wg_u32(smem, smem_e3);
    let raw0 = b.bitcast(b.f32_t, raw0_u);
    let raw1 = b.bitcast(b.f32_t, raw1_u);
    let raw2 = b.bitcast(b.f32_t, raw2_u);
    let raw3 = b.bitcast(b.f32_t, raw3_u);
    let v0 = b.fmul_nc(raw0, norm);
    let v1 = b.fmul_nc(raw1, norm);
    let v2 = b.fmul_nc(raw2, norm);
    let v3 = b.fmul_nc(raw3, norm);
    if !b.uses_subgroup_shuffle() {
        b.workgroup_barrier();
    }

    let mut best_val = v0;
    let mut best_idx = elem_local;
    for (candidate, cand_off) in [(v1, c4), (v2, c8), (v3, c12)] {
        let abs_b = b.f_abs(best_val);
        let abs_c = b.f_abs(candidate);
        let gt = b.f_gt(abs_c, abs_b);
        best_val = b.select(b.f32_t, gt, candidate, best_val);
        let cand_idx = b.uadd(elem_local, cand_off);
        best_idx = b.select(b.u32_t, gt, cand_idx, best_idx);
    }

    let maximum = fused_q8k_subgroup_abs_max_shared(
        b, smem, smem_base, lid, sub_lid, q8k_subwg, best_val, best_idx,
    );
    let (is_zero, iscale, scale) = q8k_scale_from_max(b, maximum);

    let q0 = quantize_one_q8k_lane(b, v0, iscale, is_zero, pinned);
    let q1 = quantize_one_q8k_lane(b, v1, iscale, is_zero, pinned);
    let q2 = quantize_one_q8k_lane(b, v2, iscale, is_zero, pinned);
    let q3 = quantize_one_q8k_lane(b, v3, iscale, is_zero, pinned);
    let packed = pack_four_i8_to_u32(b, [q0, q1, q2, q3]);

    let blocks128_per_tok = b.ushr(cols, c7);
    let tok_blk128_off = b.umul(tok, blocks128_per_tok);
    let blk1024_x4 = b.ushl(blk1024, c2);
    let blk256 = b.uadd(blk1024_x4, q8k_subwg);
    let blk256_x2 = b.ushl(blk256, c1);
    let blk128_in_tok = b.uadd(blk256_x2, sub_blk);
    let blk128_idx = b.uadd(tok_blk128_off, blk128_in_tok);
    let out_blk_base = b.umul(blk128_idx, c36);
    let plane_off = b.uadd(c4, word_in_sub);
    let plane_dst = b.uadd(out_blk_base, plane_off);
    if let Some(wa) = write_active {
        b.emit_if(wa, |b| {
            b.store_sb_u32(out_buf, plane_dst, packed);
        });
    } else {
        b.store_sb_u32(out_buf, plane_dst, packed);
    }

    reduce_and_store_q8k_header_with_mask(
        b,
        if b.uses_subgroup_shuffle() {
            None
        } else {
            Some(smem)
        },
        smem_base,
        lid,
        word_in_sub,
        [q0, q1, q2, q3],
        out_buf,
        out_blk_base,
        scale,
        write_active,
    );
}

/// Emits fused `[Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8K_4plane` SPIR-V 1.6 words.
///
/// Uses `local_size_x = 256` with a single `4 KiB` `[u32; 1024]` workgroup buffer; leaves read-only
/// `in_f32` unmodified so active `LoRA` adapters consume exact unrotated activations.
/// Bindings: `0` read-only `in_f32` (`vec4`), `1` read-only `sign_f32` (`vec4`),
/// `2` writable `q8k_4plane` (`u32`).
/// Push constants (`7 × u32`): `[cols, norm_bits, has_signs, use_permute, num_k_heads, repetitions, head_dim]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn fused_basis_hadamard1024_q8k_4plane(pinned: bool) -> Vec<u32> {
    fused_basis_hadamard1024_q8k_4plane_with_subgroup(pinned, false)
}

/// Emits fused `[Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8K_4plane` with optional wave64 shuffle.
#[must_use]
pub fn fused_basis_hadamard1024_q8k_4plane_with_subgroup(
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 7);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadOnly);
    let sign_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::U32, AccessMode::ReadWrite);
    let smem = b.workgroup_u32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk1024 = b.load_input_component(wid_vec, 0);
    let tok = b.load_input_component(wid_vec, 1);
    let use_permute = b.load_push(push_var, 3);
    let num_k_heads = b.load_push(push_var, 4);
    let repetitions = b.load_push(push_var, 5);
    let head_dim = b.load_push(push_var, 6);

    let (cols, norm) = emit_fused_basis_hadamard1024_smem_fwht(
        &mut b,
        Hadamard1024Input::Direct {
            in_buf,
            use_permute,
            num_k_heads,
            repetitions,
            head_dim,
        },
        sign_buf,
        smem,
        lid,
        blk1024,
        tok,
        push_var,
    );
    emit_fused_q8k_quant_phase(
        &mut b, smem, None, out_buf, lid, blk1024, tok, cols, norm, pinned, None,
    );

    b.finish_with_local_size([HADAMARD_1024_WG_X, 1, 1])
}

fn emit_two_input_hadamard1024_module(
    is_swiglu: bool,
    quant: FusedNormHadamardQuant,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let in0_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadOnly);
    let in1_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let sign_buf = b.storage_buffer(2, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::U32, AccessMode::ReadWrite);
    let mid_buf = b.storage_buffer(4, ElemType::Vec4, AccessMode::ReadWrite);
    let smem = b.workgroup_u32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk1024 = b.load_input_component(wid_vec, 0);
    let tok = b.load_input_component(wid_vec, 1);
    let write_mid = b.load_push(push_var, 3);

    let pinned = match quant {
        FusedNormHadamardQuant::Q8k { pinned } | FusedNormHadamardQuant::Q8_0 { pinned, .. } => {
            pinned
        }
    };
    let input = if is_swiglu {
        Hadamard1024Input::Swiglu {
            gate_buf: in0_buf,
            up_buf: in1_buf,
            mid_buf,
            write_mid,
            pinned,
        }
    } else {
        Hadamard1024Input::MulSigmoid {
            vals_buf: in0_buf,
            gate_buf: in1_buf,
            mid_buf,
            write_mid,
            pinned,
        }
    };

    let (cols, norm) = emit_fused_basis_hadamard1024_smem_fwht(
        &mut b, input, sign_buf, smem, lid, blk1024, tok, push_var,
    );
    match quant {
        FusedNormHadamardQuant::Q8k { pinned } => {
            emit_fused_q8k_quant_phase(
                &mut b, smem, None, out_buf, lid, blk1024, tok, cols, norm, pinned, None,
            );
        }
        FusedNormHadamardQuant::Q8_0 {
            pinned,
            native_scale,
        } => {
            emit_fused_q8_0_quant_phase(
                &mut b,
                smem,
                None,
                out_buf,
                lid,
                blk1024,
                tok,
                cols,
                norm,
                pinned,
                native_scale,
                None,
            );
        }
    }

    b.finish_with_local_size([HADAMARD_1024_WG_X, 1, 1])
}

/// Emits fused `SwiGLU + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8K_4plane` SPIR-V 1.6 words.
///
/// Uses `local_size_x = 256` with a single `4 KiB` `[u32; 1024]` workgroup buffer; when `write_mid != 0`,
/// also writes unrotated `SwiGLU(gate, up)` to `mid_out` in the same pass for `LoRA`-active `ffn_down`.
/// Bindings: `0` read-only `gate` (`f32`), `1` read-only `up` (`f32`), `2` read-only `sign_f32` (`f32`),
/// `3` writable `q8k_4plane` (`u32`), `4` writable `mid_out` (`f32`).
/// Push constants (`4 × u32`): `[cols, norm_bits, has_signs, write_mid]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn swiglu_hadamard1024_q8k_4plane(pinned: bool) -> Vec<u32> {
    swiglu_hadamard1024_q8k_4plane_with_subgroup(pinned, false)
}

/// Emits fused `SwiGLU + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8K_4plane` with optional wave64 shuffle.
#[must_use]
pub fn swiglu_hadamard1024_q8k_4plane_with_subgroup(
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_two_input_hadamard1024_module(
        true,
        FusedNormHadamardQuant::Q8k { pinned },
        use_subgroup_shuffle,
    )
}

/// Emits fused `MulSigmoid + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8K_4plane` SPIR-V 1.6 words.
///
/// Uses `local_size_x = 256` with a single `4 KiB` `[u32; 1024]` workgroup buffer; when `write_mid != 0`,
/// also writes unrotated `values * sigmoid(gate)` to `mid_out` in the same pass for `LoRA`-active `attn_output`.
/// Bindings: `0` read-only `values` (`f32`), `1` read-only `gate` (`f32`), `2` read-only `sign_f32` (`f32`),
/// `3` writable `q8k_4plane` (`u32`), `4` writable `mid_out` (`f32`).
/// Push constants (`4 × u32`): `[cols, norm_bits, has_signs, write_mid]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn mul_sigmoid_hadamard1024_q8k_4plane(pinned: bool) -> Vec<u32> {
    mul_sigmoid_hadamard1024_q8k_4plane_with_subgroup(pinned, false)
}

/// Emits fused `MulSigmoid + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8K_4plane` with optional wave64 shuffle.
#[must_use]
pub fn mul_sigmoid_hadamard1024_q8k_4plane_with_subgroup(
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_two_input_hadamard1024_module(
        false,
        FusedNormHadamardQuant::Q8k { pinned },
        use_subgroup_shuffle,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Quantizes four 256-element FWHT blocks to 32-element `Q8_0` blocks after barrier."
)]
fn emit_fused_q8_0_quant_phase(
    b: &mut ShaderBuilder,
    smem: u32,
    smem_base: Option<u32>,
    out_buf: u32,
    lid: u32,
    blk1024: u32,
    tok: u32,
    cols: u32,
    norm: u32,
    pinned: bool,
    native_scale: bool,
    write_active: Option<u32>,
) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c5 = b.const_u32(5);
    let c7 = b.const_u32(7);
    let c12 = b.const_u32(12);

    let elem_base = b.ushl(lid, c2);
    let smem_elem_base = smem_base.map_or(elem_base, |sb| b.uadd(sb, elem_base));
    let mut vals = [0_u32; 4];
    let mut abs_vals = [0_u32; 4];
    for i in 0_u32..4 {
        let idx_c = b.const_u32(i);
        let s_idx = b.uadd(smem_elem_base, idx_c);
        let s_bits = b.load_wg_u32(smem, s_idx);
        let raw = b.bitcast(b.f32_t, s_bits);
        let val = b.fmul_nc(raw, norm);
        let av = b.f_abs(val);
        let i_us = usize::try_from(i).unwrap_or(0);
        vals[i_us] = val;
        abs_vals[i_us] = av;
    }
    let max01 = b.f_max(abs_vals[0], abs_vals[1]);
    let max23 = b.f_max(abs_vals[2], abs_vals[3]);
    let local_max = b.f_max(max01, max23);
    let q8_blk_local = b.ushr(lid, c3);
    let lane_w = b.uand(lid, c7);

    let maximum = if b.uses_subgroup_shuffle() {
        let mut mx = local_max;
        for mask in [4_u32, 2, 1] {
            let oth = b.subgroup_shuffle_xor(b.f32_t, mx, mask);
            mx = b.f_max(mx, oth);
        }
        mx
    } else {
        b.workgroup_barrier();
        let smem_slot = smem_base.map_or(lid, |sb| b.uadd(sb, lid));
        let local_max_u = b.bitcast(b.u32_t, local_max);
        b.store_wg_u32(smem, smem_slot, local_max_u);
        b.workgroup_barrier();

        for stride in [4_u32, 2, 1] {
            let sc = b.const_u32(stride);
            let active = b.u_lt(lane_w, sc);
            b.emit_if(active, |b| {
                let oth_slot = b.uadd(smem_slot, sc);
                let cur_u = b.load_wg_u32(smem, smem_slot);
                let oth_u = b.load_wg_u32(smem, oth_slot);
                let cur_f = b.bitcast(b.f32_t, cur_u);
                let oth_f = b.bitcast(b.f32_t, oth_u);
                let mx = b.f_max(cur_f, oth_f);
                let mx_u = b.bitcast(b.u32_t, mx);
                b.store_wg_u32(smem, smem_slot, mx_u);
            });
            b.workgroup_barrier();
        }

        let raw_head = b.ushl(q8_blk_local, c3);
        let grp_head = smem_base.map_or(raw_head, |sb| b.uadd(sb, raw_head));
        let max_u = b.load_wg_u32(smem, grp_head);
        b.bitcast(b.f32_t, max_u)
    };
    let (scale_bits, inv_scale, zero_blk) = emit_q8_0_scale_and_inv(b, maximum, native_scale);

    let mut qs = [0_u32; 4];
    for i in 0..4 {
        qs[i] = emit_quantize_q8_0_lane(b, vals[i], inv_scale, zero_blk, pinned);
    }
    let packed = pack_four_i8_to_u32(b, qs);

    let blks32_per_tok = b.ushr(cols, c5);
    let tok_blk32_off = b.umul(tok, blks32_per_tok);
    let blk1024_blks = b.ushl(blk1024, c5);
    let blk32_in_tok = b.uadd(blk1024_blks, q8_blk_local);
    let total_blk = b.uadd(tok_blk32_off, blk32_in_tok);
    let out_blk_base = b.umul(total_blk, c12);
    let dst_word_off = b.uadd(c4, lane_w);
    let dst_word = b.uadd(out_blk_base, dst_word_off);
    let is_head = b.u_eq(lane_w, c0);
    let emit_stores = |b: &mut ShaderBuilder| {
        b.store_sb_u32(out_buf, dst_word, packed);
        b.emit_if(is_head, |b| {
            b.store_sb_u32(out_buf, out_blk_base, scale_bits);
            let p1 = b.uadd(out_blk_base, c1);
            let p2 = b.uadd(out_blk_base, c2);
            let p3 = b.uadd(out_blk_base, c3);
            b.store_sb_u32(out_buf, p1, c0);
            b.store_sb_u32(out_buf, p2, c0);
            b.store_sb_u32(out_buf, p3, c0);
        });
    };
    if let Some(wa) = write_active {
        b.emit_if(wa, emit_stores);
    } else {
        emit_stores(b);
    }
}

/// Emits fused `[Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8_0` SPIR-V 1.6 words.
///
/// Uses `local_size_x = 256` (`8` threads per `Q8_0` 32-element block, `32` blocks per `1024` block).
/// Bindings: `0` read-only `in_f32` (`vec4`), `1` read-only `sign_f32` (`vec4`),
/// `2` writable `out_q8` (`u32`).
/// Push constants (`7 × u32`): `[cols, norm_bits, has_signs, use_permute, num_k_heads, repetitions, head_dim]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn fused_basis_hadamard1024_q8_0(pinned: bool, native_scale: bool) -> Vec<u32> {
    fused_basis_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false)
}

/// Emits fused `[Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8_0` with optional wave64 shuffle.
#[must_use]
pub fn fused_basis_hadamard1024_q8_0_with_subgroup(
    pinned: bool,
    native_scale: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 7);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadOnly);
    let sign_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::U32, AccessMode::ReadWrite);
    let smem = b.workgroup_u32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk1024 = b.load_input_component(wid_vec, 0);
    let tok = b.load_input_component(wid_vec, 1);
    let use_permute = b.load_push(push_var, 3);
    let num_k_heads = b.load_push(push_var, 4);
    let repetitions = b.load_push(push_var, 5);
    let head_dim = b.load_push(push_var, 6);

    let (cols, norm) = emit_fused_basis_hadamard1024_smem_fwht(
        &mut b,
        Hadamard1024Input::Direct {
            in_buf,
            use_permute,
            num_k_heads,
            repetitions,
            head_dim,
        },
        sign_buf,
        smem,
        lid,
        blk1024,
        tok,
        push_var,
    );

    emit_fused_q8_0_quant_phase(
        &mut b,
        smem,
        None,
        out_buf,
        lid,
        blk1024,
        tok,
        cols,
        norm,
        pinned,
        native_scale,
        None,
    );

    b.finish_with_local_size([HADAMARD_1024_WG_X, 1, 1])
}

/// Emits fused `SwiGLU + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8_0` SPIR-V 1.6 words.
///
/// Uses `local_size_x = 256` (`8` threads per `Q8_0` 32-element block, `32` blocks per `1024` block);
/// when `write_mid != 0`, also writes unrotated `SwiGLU(gate, up)` to `mid_out` in the same pass for `LoRA`-active `ffn_down`.
/// Bindings: `0` read-only `gate` (`f32`), `1` read-only `up` (`f32`), `2` read-only `sign_f32` (`f32`),
/// `3` writable `out_q8` (`u32`), `4` writable `mid_out` (`f32`).
/// Push constants (`4 × u32`): `[cols, norm_bits, has_signs, write_mid]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn swiglu_hadamard1024_q8_0(pinned: bool, native_scale: bool) -> Vec<u32> {
    swiglu_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false)
}

/// Emits fused `SwiGLU + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8_0` with optional wave64 shuffle.
#[must_use]
pub fn swiglu_hadamard1024_q8_0_with_subgroup(
    pinned: bool,
    native_scale: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_two_input_hadamard1024_module(
        true,
        FusedNormHadamardQuant::Q8_0 {
            pinned,
            native_scale,
        },
        use_subgroup_shuffle,
    )
}

/// Emits fused `MulSigmoid + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8_0` SPIR-V 1.6 words.
///
/// Uses `local_size_x = 256` (`8` threads per `Q8_0` 32-element block, `32` blocks per `1024` block);
/// when `write_mid != 0`, also writes unrotated `values * sigmoid(gate)` to `mid_out` in the same pass for `LoRA`-active `attn_output`.
/// Bindings: `0` read-only `values` (`f32`), `1` read-only `gate` (`f32`), `2` read-only `sign_f32` (`f32`),
/// `3` writable `out_q8` (`u32`), `4` writable `mid_out` (`f32`).
/// Push constants (`4 × u32`): `[cols, norm_bits, has_signs, write_mid]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn mul_sigmoid_hadamard1024_q8_0(pinned: bool, native_scale: bool) -> Vec<u32> {
    mul_sigmoid_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false)
}

/// Emits fused `MulSigmoid + [Optional write mid_out] + MulSign + Hadamard(1024) + QuantQ8_0` with optional wave64 shuffle.
#[must_use]
pub fn mul_sigmoid_hadamard1024_q8_0_with_subgroup(
    pinned: bool,
    native_scale: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_two_input_hadamard1024_module(
        false,
        FusedNormHadamardQuant::Q8_0 {
            pinned,
            native_scale,
        },
        use_subgroup_shuffle,
    )
}

fn vector_exp_spirv(b: &mut ShaderBuilder, value: u32) -> u32 {
    let f_zero = b.const_f32(0.0);
    let magic = b.const_f32(12_582_912.0);
    let c_log2e = b.const_f32(f32::from_bits(0x3fb8_aa3b));
    let c_ln2_hi = b.const_f32(f32::from_bits(0x3f31_7200));
    let c_ln2_lo = b.const_f32(f32::from_bits(0x35bf_be8e));
    let c_p0 = b.const_f32(f32::from_bits(0x3c07_2010));
    let c_p1 = b.const_f32(f32::from_bits(0x3d2b_9f17));
    let c_p2 = b.const_f32(f32::from_bits(0x3e2a_af33));
    let c_p3 = b.const_f32(f32::from_bits(0x3eff_fedb));
    let c_p4 = b.const_f32(f32::from_bits(0x3f7f_fff6));
    let c23 = b.const_u32(23);
    let c_one_bits = b.const_u32(1.0_f32.to_bits());
    let c_126 = b.const_f32(126.0);
    let c_192 = b.const_f32(192.0);
    let c0_u32 = b.const_u32(0);
    let c_shift = b.const_u32(0x8200_0000);
    let c_7f = b.const_u32(0x7f00_0000);

    let z = b.fma(value, c_log2e, magic);
    let n = b.fsub_nc(z, magic);
    let neg_n = b.fsub_nc(f_zero, n);
    let rem1 = b.fma(neg_n, c_ln2_hi, value);
    let rem = b.fma(neg_n, c_ln2_lo, rem1);
    let z_bits = b.bitcast(b.u32_t, z);
    let exponent = b.ushl(z_bits, c23);
    let k_bits = b.uadd(exponent, c_one_bits);
    let k = b.bitcast(b.f32_t, k_bits);
    let sq = b.fmul_nc(rem, rem);
    let p_a = b.fma(c_p0, rem, c_p1);
    let p_b = b.fma(c_p2, rem, c_p3);
    let inner = b.fma(p_a, sq, p_b);
    let p_tail = b.fmul_nc(c_p4, rem);
    let poly = b.fma(inner, sq, p_tail);
    let normal = b.fma(poly, k, k);

    let abs_n = b.f_abs(n);
    let gt_126 = b.f_gt(abs_n, c_126);
    let gt_192 = b.f_gt(abs_n, c_192);
    let n_gt_zero = b.f_gt(n, f_zero);
    let shift = b.select(b.u32_t, n_gt_zero, c0_u32, c_shift);
    let s1_bits = b.uadd(shift, c_7f);
    let s1 = b.bitcast(b.f32_t, s1_bits);
    let s1_sq = b.fmul_nc(s1, s1);
    let s2_bits = b.usub(exponent, shift);
    let s2 = b.bitcast(b.f32_t, s2_bits);
    let s2_poly = b.fma(s2, poly, s2);
    let scaled = b.fmul_nc(s2_poly, s1);
    let over = b.select(b.f32_t, gt_192, s1_sq, scaled);
    b.select(b.f32_t, gt_126, over, normal)
}

fn emit_silu_mul(b: &mut ShaderBuilder, g: u32, u: u32, pinned: bool) -> u32 {
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let neg_g = b.fsub_nc(f_zero, g);
    let exp_neg_g = if pinned {
        vector_exp_spirv(b, neg_g)
    } else {
        b.f_exp(neg_g)
    };
    let denom = b.fadd_nc(f_one, exp_neg_g);
    if pinned {
        let num = b.fmul_nc(g, u);
        b.fdiv(num, denom)
    } else {
        let silu = b.fdiv(g, denom);
        b.fmul_nc(u, silu)
    }
}

fn emit_mul_sigmoid(b: &mut ShaderBuilder, v: u32, g: u32, pinned: bool) -> u32 {
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let neg_g = b.fsub_nc(f_zero, g);
    let exp_neg_g = if pinned {
        vector_exp_spirv(b, neg_g)
    } else {
        b.f_exp(neg_g)
    };
    let denom = b.fadd_nc(f_one, exp_neg_g);
    if pinned {
        b.fdiv(v, denom)
    } else {
        let sig = b.fdiv(f_one, denom);
        b.fmul_nc(v, sig)
    }
}

/// Emits GPU `SwiGLU` activation (`u * silu(g)` / `(g * u) / (1 + exp(-g))`) SPIR-V 1.6 words.
///
/// Bindings: `0` read-only `gate` (`f32`), `1` read-only `up` (`f32`), `2` writable `out` (`f32`).
/// Push constants (`1 Ã— u32`): `[count]`. Dispatch: `(count.div_ceil(64), 1, 1)`.
#[must_use]
pub fn ffn_swiglu_f32(pinned: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let count = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(idx, count);
    b.emit_if(in_bounds, |b| {
        let g = b.load_sb_f32(gate_buf, idx);
        let u = b.load_sb_f32(up_buf, idx);
        let res = emit_silu_mul(b, g, u, pinned);
        b.store_sb_f32(out_buf, idx, res);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Stores fused gate+up+SwiGLU outputs across up to 4 clamped token columns."
)]
fn store_4tok_gate_up_swiglu_outputs(
    b: &mut ShaderBuilder,
    tok_clamped: &[u32; 4],
    gate_vals: &[u32; 4],
    up_vals: &[u32; 4],
    out_buf: u32,
    row: u32,
    rows: u32,
    tokens: u32,
    pinned_swiglu: bool,
) {
    for (&tk, (&g_val, &u_val)) in tok_clamped.iter().zip(gate_vals.iter().zip(up_vals)) {
        let valid = b.u_lt(tk, tokens);
        b.emit_if(valid, |b| {
            let tok_out = b.umul(tk, rows);
            let out_idx = b.uadd(tok_out, row);
            let res = emit_silu_mul(b, g_val, u_val, pinned_swiglu);
            b.store_sb_f32(out_buf, out_idx, res);
        });
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum GateUpGemvDispatch {
    Coalesced,
    SplitK,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Emits Split-K body for PQ2_0 x Q8_K gate+up+SwiGLU GEMV."
)]
fn emit_pq2_q8k_gate_up_swiglu_splitk_body(
    b: &mut ShaderBuilder,
    push_var: u32,
    gate_buf: u32,
    up_buf: u32,
    act_buf: u32,
    out_buf: u32,
    use_sdot: bool,
    fused: bool,
    pinned_swiglu: bool,
) {
    let smem_acc = b.workgroup_u32_array(512);
    let ids = setup_splitk_gemv(b, push_var);
    b.emit_if(ids.wg_ok, |b| {
        let gate_acc = b.local_f32_var();
        let up_acc = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(gate_acc, f_zero);
        b.store_var(up_acc, f_zero);

        b.emit_if(ids.row_ok, |b| {
            let c2 = b.const_u32(2);
            let c136 = b.const_u32(136);
            let coords = coalesced_544_lane_coords(b, ids.lane);
            let rg_tiles = b.umul(ids.rg, ids.blocks_per_row);
            let rg_vec_base = b.umul(rg_tiles, c136);
            let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
            let tok_act_vec_base = b.umul(ids.token, act_vecs_per_token);

            emit_2x_k_loop(
                b,
                ids.wy,
                ids.blocks_per_row,
                4,
                |b, blk| load_pq2_dual_weight_block(b, gate_buf, up_buf, rg_vec_base, &coords, blk),
                |b, w| {
                    eval_pq2_q8k_uvec4_blocks(
                        b,
                        act_buf,
                        tok_act_vec_base,
                        w.gate.blk,
                        [w.gate, w.up],
                        [gate_acc, up_acc],
                        use_sdot,
                        fused,
                    );
                },
            );
        });

        let gate_partial = b.load_var_f32(gate_acc);
        let up_partial = b.load_var_f32(up_acc);
        finalize_splitk_gate_up_swiglu_store(
            b,
            smem_acc,
            out_buf,
            &ids,
            gate_partial,
            up_partial,
            pinned_swiglu,
        );
    });
}

fn emit_pq2_q8k_gate_up_swiglu_gemv(
    use_sdot: bool,
    fused: bool,
    pinned_swiglu: bool,
    dispatch: GateUpGemvDispatch,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    if dispatch == GateUpGemvDispatch::SplitK {
        emit_pq2_q8k_gate_up_swiglu_splitk_body(
            &mut b,
            push_var,
            gate_buf,
            up_buf,
            act_buf,
            out_buf,
            use_sdot,
            fused,
            pinned_swiglu,
        );
        return b.finish_with_local_size([64, 4, 1]);
    }

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let gate_acc = b.local_f32_var();
        let up_acc = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(gate_acc, f_zero);
        b.store_var(up_acc, f_zero);

        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let c136 = b.const_u32(136);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_base = b.umul(token, act_vecs_per_token);

        emit_2x_k_loop(
            b,
            c0,
            blocks_per_row,
            1,
            |b, blk| load_pq2_dual_weight_block(b, gate_buf, up_buf, rg_vec_base, &coords, blk),
            |b, w| {
                eval_pq2_q8k_uvec4_blocks(
                    b,
                    act_buf,
                    tok_act_vec_base,
                    w.gate.blk,
                    [w.gate, w.up],
                    [gate_acc, up_acc],
                    use_sdot,
                    fused,
                );
            },
        );

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let gate_val = b.load_var_f32(gate_acc);
        let up_val = b.load_var_f32(up_acc);
        let res = emit_silu_mul(b, gate_val, up_val, pinned_swiglu);
        b.store_sb_f32(out_buf, out_idx, res);
    });

    b.finish()
}

/// Emits fused coalesced 64-row `PQ2_0` × 4-plane `Q8_K` `gate + up + SwiGLU` GEMV SPIR-V 1.6 words.
///
/// Bindings: `0` read-only coalesced `gate_weights` (`136` `uvec4`/tile), `1` read-only coalesced
/// `up_weights`, `2` read-only 4-plane `Q8_K` (`9` `uvec4`/block), `3` writable `output` (`f32`).
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gate_up_swiglu_gemv_coalesced(
    use_sdot: bool,
    fused: bool,
    pinned_swiglu: bool,
) -> Vec<u32> {
    emit_pq2_q8k_gate_up_swiglu_gemv(
        use_sdot,
        fused,
        pinned_swiglu,
        GateUpGemvDispatch::Coalesced,
    )
}

/// Emits intra-workgroup 4-way Split-K fused coalesced `PQ2_0` × 4-plane `Q8_K` `gate + up + SwiGLU` GEMV (`(64, 4, 1)`).
///
/// Uses `smem_acc[2 * 64 * 4]` (`2 KiB`) to reduce `gate` and `up` partial sums across `wy`, executing
/// `SwiGLU` on `wy == 0`. Dispatch grid: `(rows.div_ceil(64), tokens, 1)`.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8k_gate_up_swiglu_gemv_splitk(
    use_sdot: bool,
    fused: bool,
    pinned_swiglu: bool,
) -> Vec<u32> {
    emit_pq2_q8k_gate_up_swiglu_gemv(use_sdot, fused, pinned_swiglu, GateUpGemvDispatch::SplitK)
}

/// Emits fused coalesced 64-row × 4-token-tiled `PQ2_0` × 4-plane `Q8_K` `gate + up + SwiGLU` GEMM SPIR-V 1.6 words.
///
/// Supports multi-tile prefill (`grid.y = tokens.div_ceil(4)` with `tok_base = wg_y * 4`,
/// clamped activation loads, and `tok < tokens` output store predication).
/// Bindings: `0` read-only `gate_weights`, `1` read-only `up_weights`, `2` read-only `act_q8k`,
/// `3` writable `output` (`f32`). Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(4), 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Fused 4-token PQ2_0 × Q8_K gate+up+SwiGLU GEMM sharing activation loads across both weights."
)]
pub fn pq2_q8k_gate_up_swiglu_4tok_coalesced(
    use_sdot: bool,
    fused: bool,
    pinned_swiglu: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let gate_accs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let up_accs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        for (&gv, &uv) in gate_accs.iter().zip(&up_accs) {
            b.store_var(gv, f_zero);
            b.store_var(uv, f_zero);
        }

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c9 = b.const_u32(9);
        let c63 = b.const_u32(63);
        let c136 = b.const_u32(136);

        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let (tok_clamped, tok_act_vec_bases) =
            clamp_four_token_act_bases(b, tok_base, tokens, act_vecs_per_token);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_vec_off = b.umul(blk, c136);
            let tile_vec_base = b.uadd(rg_vec_base, blk_vec_off);
            let (g_scale, gw0, gw1) =
                load_coalesced_544_scale_and_vecs(b, gate_buf, tile_vec_base, &coords);
            let (u_scale, uw0, uw1) =
                load_coalesced_544_scale_and_vecs(b, up_buf, tile_vec_base, &coords);
            let act_vec_off = b.umul(blk, c9);
            let act_vec_bases = tok_act_vec_bases.map(|base| b.uadd(base, act_vec_off));
            let mut gate_int_sums = [b.const_i32(0); 4];
            let mut up_int_sums = [b.const_i32(0); 4];

            for word_j in 0_usize..8 {
                let w_comp = u32::try_from(word_j % 4).unwrap_or(0);
                let gw_vec = if word_j < 4 { gw0 } else { gw1 };
                let uw_vec = if word_j < 4 { uw0 } else { uw1 };
                let g_packed = b.composite_extract(b.u32_t, gw_vec, w_comp);
                let u_packed = b.composite_extract(b.u32_t, uw_vec, w_comp);
                let g_pq = coalesced_pq2_unpack_4digits(b, g_packed);
                let u_pq = coalesced_pq2_unpack_4digits(b, u_packed);
                let plane_vec_off = b.const_u32(1 + u32::try_from(word_j).unwrap_or(0));
                for t_idx in 0_usize..4 {
                    let plane_vec_idx = b.uadd(act_vec_bases[t_idx], plane_vec_off);
                    let plane_vec = b.load_sb_uvec4(act_buf, plane_vec_idx);
                    let plane_words: [u32; 4] = std::array::from_fn(|digit| {
                        b.composite_extract(b.u32_t, plane_vec, u32::try_from(digit).unwrap_or(0))
                    });
                    gate_int_sums[t_idx] = dot_pq2_4digits_acc_words(
                        b,
                        g_pq,
                        plane_words,
                        gate_int_sums[t_idx],
                        use_sdot,
                    );
                    up_int_sums[t_idx] = dot_pq2_4digits_acc_words(
                        b,
                        u_pq,
                        plane_words,
                        up_int_sums[t_idx],
                        use_sdot,
                    );
                }
            }

            for t_idx in 0_usize..4 {
                let a_vec_base = act_vec_bases[t_idx];
                let hdr_vec = b.load_sb_uvec4(act_buf, a_vec_base);
                let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
                let act_scale = b.bitcast(b.f32_t, act_scale_u32);
                let hsum_u32 = b.composite_extract(b.u32_t, hdr_vec, 1);
                let half_sum = b.bitcast(b.i32_t, hsum_u32);

                for (int_sum, w_scale, acc_var) in [
                    (gate_int_sums[t_idx], g_scale, gate_accs[t_idx]),
                    (up_int_sums[t_idx], u_scale, up_accs[t_idx]),
                ] {
                    let corrected = b.isub(int_sum, half_sum);
                    let float_dot = b.i32_to_f32(corrected);
                    let d = b.fmul_nc(w_scale, act_scale);
                    let prev = b.load_var_f32(acc_var);
                    let next = if fused {
                        b.fma(d, float_dot, prev)
                    } else {
                        let prod = b.fmul_nc(d, float_dot);
                        b.fadd_nc(prev, prod)
                    };
                    b.store_var(acc_var, next);
                }
            }
        });

        let gate_vals = gate_accs.map(|v| b.load_var_f32(v));
        let up_vals = up_accs.map(|v| b.load_var_f32(v));
        store_4tok_gate_up_swiglu_outputs(
            b,
            &tok_clamped,
            &gate_vals,
            &up_vals,
            out_buf,
            row,
            rows,
            tokens,
            pinned_swiglu,
        );
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Emits Split-K body for PQ2_0 x Q8_0 gate+up+SwiGLU GEMV."
)]
fn emit_pq2_q8_0_gate_up_swiglu_splitk_body(
    b: &mut ShaderBuilder,
    push_var: u32,
    gate_buf: u32,
    up_buf: u32,
    act_buf: u32,
    out_buf: u32,
    use_sdot: bool,
    pinned_swiglu: bool,
) {
    let smem_acc = b.workgroup_u32_array(512);
    let ids = setup_splitk_gemv(b, push_var);
    b.emit_if(ids.wg_ok, |b| {
        let gate_acc = b.local_f32_var();
        let up_acc = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(gate_acc, f_zero);
        b.store_var(up_acc, f_zero);

        b.emit_if(ids.row_ok, |b| {
            let c2 = b.const_u32(2);
            let c136 = b.const_u32(136);
            let coords = coalesced_544_lane_coords(b, ids.lane);
            let rg_tiles = b.umul(ids.rg, ids.blocks_per_row);
            let rg_vec_base = b.umul(rg_tiles, c136);
            let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
            let tok_act_vec_base = b.umul(ids.token, act_vecs_per_token);

            emit_2x_k_loop(
                b,
                ids.wy,
                ids.blocks_per_row,
                4,
                |b, blk| load_pq2_dual_weight_block(b, gate_buf, up_buf, rg_vec_base, &coords, blk),
                |b, w| {
                    eval_pq2_q8_0_uvec4_blocks(
                        b,
                        act_buf,
                        tok_act_vec_base,
                        w.gate.blk,
                        [w.gate, w.up],
                        [gate_acc, up_acc],
                        use_sdot,
                    );
                },
            );
        });

        let gate_partial = b.load_var_f32(gate_acc);
        let up_partial = b.load_var_f32(up_acc);
        finalize_splitk_gate_up_swiglu_store(
            b,
            smem_acc,
            out_buf,
            &ids,
            gate_partial,
            up_partial,
            pinned_swiglu,
        );
    });
}

fn emit_pq2_q8_0_gate_up_swiglu_gemv(
    use_sdot: bool,
    pinned_swiglu: bool,
    dispatch: GateUpGemvDispatch,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    if dispatch == GateUpGemvDispatch::SplitK {
        emit_pq2_q8_0_gate_up_swiglu_splitk_body(
            &mut b,
            push_var,
            gate_buf,
            up_buf,
            act_buf,
            out_buf,
            use_sdot,
            pinned_swiglu,
        );
        return b.finish_with_local_size([64, 4, 1]);
    }

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let gate_acc = b.local_f32_var();
        let up_acc = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(gate_acc, f_zero);
        b.store_var(up_acc, f_zero);

        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let c136 = b.const_u32(136);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_base = b.umul(token, act_vecs_per_token);

        emit_2x_k_loop(
            b,
            c0,
            blocks_per_row,
            1,
            |b, blk| load_pq2_dual_weight_block(b, gate_buf, up_buf, rg_vec_base, &coords, blk),
            |b, w| {
                eval_pq2_q8_0_uvec4_blocks(
                    b,
                    act_buf,
                    tok_act_vec_base,
                    w.gate.blk,
                    [w.gate, w.up],
                    [gate_acc, up_acc],
                    use_sdot,
                );
            },
        );

        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let gate_val = b.load_var_f32(gate_acc);
        let up_val = b.load_var_f32(up_acc);
        let res = emit_silu_mul(b, gate_val, up_val, pinned_swiglu);
        b.store_sb_f32(out_buf, out_idx, res);
    });

    b.finish()
}

/// Emits fused coalesced 64-row `PQ2_0` × `Q8_0` `gate + up + SwiGLU` GEMV SPIR-V 1.6 words.
///
/// Bindings: `0` read-only `gate_weights`, `1` read-only `up_weights`, `2` read-only `Q8Block`
/// (`3` `uvec4`/block), `3` writable `output` (`f32`).
#[must_use]
pub fn pq2_q8_0_gate_up_swiglu_gemv_coalesced(use_sdot: bool, pinned_swiglu: bool) -> Vec<u32> {
    emit_pq2_q8_0_gate_up_swiglu_gemv(use_sdot, pinned_swiglu, GateUpGemvDispatch::Coalesced)
}

/// Emits intra-workgroup 4-way Split-K fused coalesced `PQ2_0` × `Q8_0` `gate + up + SwiGLU` GEMV (`(64, 4, 1)`).
///
/// Uses `smem_acc[2 * 64 * 4]` (`2 KiB`) to reduce `gate` and `up` partial sums across `wy`, executing
/// `SwiGLU` on `wy == 0`. Dispatch grid: `(rows.div_ceil(64), tokens, 1)`.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn pq2_q8_0_gate_up_swiglu_gemv_splitk(use_sdot: bool, pinned_swiglu: bool) -> Vec<u32> {
    emit_pq2_q8_0_gate_up_swiglu_gemv(use_sdot, pinned_swiglu, GateUpGemvDispatch::SplitK)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates one 32-element group of PQ2_0 × Q8_0 across 4 tokens streaming 1 token uvec4 at a time."
)]
fn pq2_q8_0_gate_up_4tok_group_step(
    b: &mut ShaderBuilder,
    gw0: u32,
    gw1: u32,
    uw0: u32,
    uw1: u32,
    act_buf: u32,
    blk_act_vec_bases: [u32; 4],
    grp: u32,
    use_sdot: bool,
    gate_block_sums: &mut [u32; 4],
    up_block_sums: &mut [u32; 4],
) {
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let grp_vec_bases = if grp == 0 {
        blk_act_vec_bases
    } else {
        let grp_off_c = b.const_u32(grp * 3);
        blk_act_vec_bases.map(|base| b.uadd(base, grp_off_c))
    };
    let mut gate_ints = [b.const_i32(0); 4];
    let mut up_ints = [b.const_i32(0); 4];

    for pair_idx in 0_u32..2 {
        let word_j = grp * 2 + pair_idx;
        let w_comp = word_j % 4;
        let gw_vec = if word_j < 4 { gw0 } else { gw1 };
        let uw_vec = if word_j < 4 { uw0 } else { uw1 };
        let g_word = b.composite_extract(b.u32_t, gw_vec, w_comp);
        let u_word = b.composite_extract(b.u32_t, uw_vec, w_comp);
        let g_bytes = [
            g_word,
            b.ushr(g_word, c8),
            b.ushr(g_word, c16),
            b.ushr(g_word, c24),
        ];
        let u_bytes = [
            u_word,
            b.ushr(u_word, c8),
            b.ushr(u_word, c16),
            b.ushr(u_word, c24),
        ];

        let aw_vec_off = b.const_u32(1 + pair_idx);
        if use_sdot {
            let g_packed = g_bytes.map(|rb| swar_pack_4x2bit_to_4xi8(b, rb));
            let u_packed = u_bytes.map(|rb| swar_pack_4x2bit_to_4xi8(b, rb));
            for k in 0_usize..4 {
                let aw_idx = b.uadd(grp_vec_bases[k], aw_vec_off);
                let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
                for comp in 0_usize..4 {
                    let aw = b.composite_extract(b.u32_t, aw_vec, u32::try_from(comp).unwrap_or(0));
                    let g_dot = b.sdot_packed(g_packed[comp], aw);
                    gate_ints[k] = b.iadd(gate_ints[k], g_dot);
                    let u_dot = b.sdot_packed(u_packed[comp], aw);
                    up_ints[k] = b.iadd(up_ints[k], u_dot);
                }
            }
        } else {
            for k in 0_usize..4 {
                let aw_idx = b.uadd(grp_vec_bases[k], aw_vec_off);
                let aw_vec = b.load_sb_uvec4(act_buf, aw_idx);
                for comp in 0_usize..4 {
                    let aw = b.composite_extract(b.u32_t, aw_vec, u32::try_from(comp).unwrap_or(0));
                    let g_dot = portable_dot4_from_2bit_byte(b, g_bytes[comp], aw);
                    gate_ints[k] = b.iadd(gate_ints[k], g_dot);
                    let u_dot = portable_dot4_from_2bit_byte(b, u_bytes[comp], aw);
                    up_ints[k] = b.iadd(up_ints[k], u_dot);
                }
            }
        }
    }

    for k in 0_usize..4 {
        let hdr_vec = b.load_sb_uvec4(act_buf, grp_vec_bases[k]);
        let u = b.composite_extract(b.u32_t, hdr_vec, 0);
        let act_scale = b.bitcast(b.f32_t, u);

        let g_f32 = b.i32_to_f32(gate_ints[k]);
        let g_scaled = b.fmul_nc(act_scale, g_f32);
        gate_block_sums[k] = b.fadd_nc(gate_block_sums[k], g_scaled);

        let u_f32 = b.i32_to_f32(up_ints[k]);
        let u_scaled = b.fmul_nc(act_scale, u_f32);
        up_block_sums[k] = b.fadd_nc(up_block_sums[k], u_scaled);
    }
}

/// Emits fused coalesced 64-row × 4-token-tiled `PQ2_0` × `Q8_0` `gate + up + SwiGLU` GEMM SPIR-V 1.6 words.
///
/// Supports multi-tile prefill (`grid.y = tokens.div_ceil(4)` with `tok_base = wg_y * 4`,
/// clamped activation loads, and `tok < tokens` output store predication).
/// Bindings: `0` read-only `gate_weights`, `1` read-only `up_weights`, `2` read-only `act_q8_0`
/// (`3` `uvec4`/32-elem group), `3` writable `output` (`f32`). Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(4), 1)`.
#[must_use]
pub fn pq2_q8_0_gate_up_swiglu_4tok_coalesced(use_sdot: bool, pinned_swiglu: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let gate_accs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let up_accs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        for (&gv, &uv) in gate_accs.iter().zip(&up_accs) {
            b.store_var(gv, f_zero);
            b.store_var(uv, f_zero);
        }

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c12 = b.const_u32(12);
        let c63 = b.const_u32(63);
        let c136 = b.const_u32(136);

        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let (tok_clamped, tok_act_vec_bases) =
            clamp_four_token_act_bases(b, tok_base, tokens, act_vecs_per_token);
        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_vec_off = b.umul(blk, c136);
            let tile_vec_base = b.uadd(rg_vec_base, blk_vec_off);
            let (g_scale, gw0, gw1) =
                load_coalesced_544_scale_and_vecs(b, gate_buf, tile_vec_base, &coords);
            let (u_scale, uw0, uw1) =
                load_coalesced_544_scale_and_vecs(b, up_buf, tile_vec_base, &coords);
            let blk_act_vec_off = b.umul(blk, c12);
            let blk_act_vec_bases = tok_act_vec_bases.map(|base| b.uadd(base, blk_act_vec_off));

            let mut gate_block_sums = [f_zero; 4];
            let mut up_block_sums = [f_zero; 4];
            for grp in 0_u32..4 {
                pq2_q8_0_gate_up_4tok_group_step(
                    b,
                    gw0,
                    gw1,
                    uw0,
                    uw1,
                    act_buf,
                    blk_act_vec_bases,
                    grp,
                    use_sdot,
                    &mut gate_block_sums,
                    &mut up_block_sums,
                );
            }

            for k in 0_usize..4 {
                for (block_sum, w_scale, acc_var) in [
                    (gate_block_sums[k], g_scale, gate_accs[k]),
                    (up_block_sums[k], u_scale, up_accs[k]),
                ] {
                    let prev = b.load_var_f32(acc_var);
                    let contrib = b.fmul_nc(w_scale, block_sum);
                    let next = b.fadd_nc(prev, contrib);
                    b.store_var(acc_var, next);
                }
            }
        });

        let gate_vals = gate_accs.map(|v| b.load_var_f32(v));
        let up_vals = up_accs.map(|v| b.load_var_f32(v));
        store_4tok_gate_up_swiglu_outputs(
            b,
            &tok_clamped,
            &gate_vals,
            &up_vals,
            out_buf,
            row,
            rows,
            tokens,
            pinned_swiglu,
        );
    });

    b.finish()
}

fn init_ptq1_lane_vars(b: &mut ShaderBuilder, pinned_4lane: bool) -> [u32; 4] {
    let f_zero = b.const_f32(0.0);
    let vars = if pinned_4lane {
        [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ]
    } else {
        let v = b.local_f32_var();
        [v, v, v, v]
    };
    let init_count = if pinned_4lane { 4 } else { 1 };
    for &var in &vars[..init_count] {
        b.store_var(var, f_zero);
    }
    vars
}

#[expect(
    clippy::too_many_arguments,
    reason = "Emits Split-K body for PTQ1_0 x Q8_0 gate+up+SwiGLU GEMV."
)]
fn emit_ptq1_q8_0_gate_up_swiglu_splitk_body(
    b: &mut ShaderBuilder,
    push_var: u32,
    gate_buf: u32,
    up_buf: u32,
    act_buf: u32,
    out_buf: u32,
    use_sdot: bool,
    pinned_4lane: bool,
    pinned_swiglu: bool,
) {
    let smem_acc = b.workgroup_u32_array(512);
    let ids = setup_splitk_gemv(b, push_var);
    b.emit_if(ids.wg_ok, |b| {
        let gate_vars = init_ptq1_lane_vars(b, pinned_4lane);
        let up_vars = init_ptq1_lane_vars(b, pinned_4lane);

        b.emit_if(ids.row_ok, |b| {
            let c2 = b.const_u32(2);
            let c448 = b.const_u32(448);
            let rg_tiles = b.umul(ids.rg, ids.blocks_per_row);
            let rg_base = b.umul(rg_tiles, c448);
            let act_vecs_per_token = b.ushr(ids.act_words_per_token, c2);
            let tok_act_vec_base = b.umul(ids.token, act_vecs_per_token);

            emit_2x_k_loop(
                b,
                ids.wy,
                ids.blocks_per_row,
                4,
                |b, blk| load_ptq1_dual_weight_block(b, gate_buf, up_buf, rg_base, ids.lane, blk),
                |b, w| {
                    eval_ptq1_q8_0_dual_uvec4_gemv_block(
                        b,
                        act_buf,
                        tok_act_vec_base,
                        &w,
                        use_sdot,
                        pinned_4lane,
                        &gate_vars,
                        &up_vars,
                    );
                },
            );
        });

        let gate_partial = finalize_ptq1_lane_vars(b, &gate_vars, pinned_4lane);
        let up_partial = finalize_ptq1_lane_vars(b, &up_vars, pinned_4lane);
        finalize_splitk_gate_up_swiglu_store(
            b,
            smem_acc,
            out_buf,
            &ids,
            gate_partial,
            up_partial,
            pinned_swiglu,
        );
    });
}

fn emit_ptq1_q8_0_gate_up_swiglu_gemv(
    use_sdot: bool,
    pinned_4lane: bool,
    pinned_swiglu: bool,
    dispatch: GateUpGemvDispatch,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    if dispatch == GateUpGemvDispatch::SplitK {
        emit_ptq1_q8_0_gate_up_swiglu_splitk_body(
            &mut b,
            push_var,
            gate_buf,
            up_buf,
            act_buf,
            out_buf,
            use_sdot,
            pinned_4lane,
            pinned_swiglu,
        );
        return b.finish_with_local_size([64, 4, 1]);
    }

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let token = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(token, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let gate_vars = init_ptq1_lane_vars(b, pinned_4lane);
        let up_vars = init_ptq1_lane_vars(b, pinned_4lane);

        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let c448 = b.const_u32(448);

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c448);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_base = b.umul(token, act_vecs_per_token);

        emit_2x_k_loop(
            b,
            c0,
            blocks_per_row,
            1,
            |b, blk| load_ptq1_dual_weight_block(b, gate_buf, up_buf, rg_base, lane, blk),
            |b, w| {
                eval_ptq1_q8_0_dual_uvec4_gemv_block(
                    b,
                    act_buf,
                    tok_act_vec_base,
                    &w,
                    use_sdot,
                    pinned_4lane,
                    &gate_vars,
                    &up_vars,
                );
            },
        );

        let gate_val = finalize_ptq1_lane_vars(b, &gate_vars, pinned_4lane);
        let up_val = finalize_ptq1_lane_vars(b, &up_vars, pinned_4lane);
        let tok_out = b.umul(token, rows);
        let out_idx = b.uadd(tok_out, row);
        let res = emit_silu_mul(b, gate_val, up_val, pinned_swiglu);
        b.store_sb_f32(out_buf, out_idx, res);
    });

    b.finish()
}

/// Emits fused coalesced 64-row `PTQ1_0` × `Q8_0` `gate + up + SwiGLU` GEMV SPIR-V 1.6 words.
///
/// Bindings: `0` read-only coalesced `gate_weights` (`448` `u32`/block-tile), `1` read-only
/// `up_weights`, `2` read-only `Q8Block` (`3` `uvec4`/32-elem block), `3` writable `output` (`f32`).
#[must_use]
pub fn ptq1_q8_0_gate_up_swiglu_gemv_coalesced(
    use_sdot: bool,
    pinned_4lane: bool,
    pinned_swiglu: bool,
) -> Vec<u32> {
    emit_ptq1_q8_0_gate_up_swiglu_gemv(
        use_sdot,
        pinned_4lane,
        pinned_swiglu,
        GateUpGemvDispatch::Coalesced,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Applies SwiGLU, optional ±1 sign flip, and 1024-point in-LDS FWHT for fused decode FFN epilogues."
)]
fn emit_fused_swiglu_h1024_epilogue(
    b: &mut ShaderBuilder,
    smem: u32,
    sign_buf: u32,
    lid: u32,
    blk1024: u32,
    elem_base: u32,
    has_signs: u32,
    g_vals: [u32; 4],
    u_vals: [u32; 4],
    pinned: bool,
) {
    let out_elems = [0_usize, 1, 2, 3].map(|i| emit_silu_mul(b, g_vals[i], u_vals[i], pinned));
    let swiglu_vec = b.composite_construct(b.vec4f32_t, &out_elems);
    let val_vec_var = b.local_vec4_var();
    b.store_var(val_vec_var, swiglu_vec);

    let c0 = b.const_u32(0);
    let c8 = b.const_u32(8);
    let signs_active = b.u_ne(has_signs, c0);
    let blk_vec_off = b.ushl(blk1024, c8);
    let dst_vec_base = b.uadd(blk_vec_off, lid);
    b.emit_if(signs_active, |b| {
        let sign_vec = b.load_sb_vec4(sign_buf, dst_vec_base);
        let cur_vec = b.load_var_vec4(val_vec_var);
        let scaled_vec = b.fmul_vec4_nc(cur_vec, sign_vec);
        b.store_var(val_vec_var, scaled_vec);
    });
    let final_vec = b.load_var_vec4(val_vec_var);
    let chunk_vals = [0_u32, 1, 2, 3].map(|lane| b.composite_extract(b.f32_t, final_vec, lane));
    emit_hadamard1024_from_contiguous_chunk_vals(b, smem, None, lid, elem_base, chunk_vals);
}

/// Emits single-pass fused `PQ2_0` × 4-plane `Q8_K` `gate + up + SwiGLU + MulSign + Hadamard(1024) + QuantQ8K_4plane`
/// GPU decode SPIR-V 1.6 words.
///
/// Each workgroup (`local_size_x = 256`, 4 contiguous rows per thread) computes 1,024 `gate` and
/// `up` projections, applies `SwiGLU`, stores the 1,024 intermediate values into `4 KiB` LDS
/// (`[u32; 1024]`), multiplies by optional `±1` signs, runs the 10-stage in-LDS `WHT-1024`, and
/// quantizes directly into 8 `Q8_K_4plane` (128-element) blocks ready for `ffn_down`.
///
/// Bindings: `0` read-only coalesced `gate_weights` (`136` `uvec4`/tile), `1` read-only coalesced
/// `up_weights` (`136` `uvec4`/tile), `2` read-only 4-plane `Q8_K` input (`9` `uvec4`/block),
/// `3` read-only `sign_f32` (`vec4`), `4` writable 4-plane `Q8_K` output (`u32`, `36` words/block).
/// Push constants (`4 × u32`): `[feed_forward, blocks_per_row, norm_bits, has_signs]`.
/// Dispatch: `(feed_forward / 1024, 1, 1)`.
#[must_use]
pub fn pq2_q8k_gate_up_swiglu_h1024_q8k_decode(
    use_sdot: bool,
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(use_sdot, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_in_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let sign_buf = b.storage_buffer(3, ElemType::Vec4, AccessMode::ReadOnly);
    let act_out_buf = b.storage_buffer(4, ElemType::U32, AccessMode::ReadWrite);
    let smem = b.workgroup_u32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk1024 = b.load_input_component(wid_vec, 0);

    let feed_forward = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let norm_bits = b.load_push(push_var, 2);
    let has_signs = b.load_push(push_var, 3);
    let norm = b.bitcast(b.f32_t, norm_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c6 = b.const_u32(6);
    let c63 = b.const_u32(63);
    let c136 = b.const_u32(136);
    let c1024 = b.const_u32(1024);
    let f_zero = b.const_f32(0.0);

    let elem_base = b.ushl(lid, c2);
    let blk1024_base = b.umul(blk1024, c1024);
    let row_base = b.uadd(blk1024_base, elem_base);
    // All 4 contiguous rows (elem_base + 0..4) share one 64-row coalesced tile.
    let rg = b.ushr(row_base, c6);
    let lane_base = b.uand(row_base, c63);
    let rg_tiles = b.umul(rg, blocks_per_row);
    let rg_vec_base = b.umul(rg_tiles, c136);

    let coords = std::array::from_fn::<_, 4, _>(|r| {
        let lane_r = if r == 0 {
            lane_base
        } else {
            let off_c = b.const_u32(u32::try_from(r).unwrap_or(0));
            b.uadd(lane_base, off_c)
        };
        coalesced_544_lane_coords(&mut b, lane_r)
    });

    let gate_accs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
    let up_accs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
    for i in 0_usize..4 {
        b.store_var(gate_accs[i], f_zero);
        b.store_var(up_accs[i], f_zero);
    }

    b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
        // Process 2 rows per call (N = 4: gate/up pair) to cap VGPR pressure while reusing act loads.
        for pair in 0_usize..2 {
            let i0 = pair * 2;
            let i1 = i0 + 1;
            let w0 = load_pq2_dual_weight_block(b, gate_buf, up_buf, rg_vec_base, &coords[i0], blk);
            let w1 = load_pq2_dual_weight_block(b, gate_buf, up_buf, rg_vec_base, &coords[i1], blk);
            eval_pq2_q8k_uvec4_blocks(
                b,
                act_in_buf,
                c0,
                blk,
                [w0.gate, w0.up, w1.gate, w1.up],
                [gate_accs[i0], up_accs[i0], gate_accs[i1], up_accs[i1]],
                use_sdot,
                pinned,
            );
        }
    });

    let g_vals = gate_accs.map(|v| b.load_var_f32(v));
    let u_vals = up_accs.map(|v| b.load_var_f32(v));
    emit_fused_swiglu_h1024_epilogue(
        &mut b, smem, sign_buf, lid, blk1024, elem_base, has_signs, g_vals, u_vals, pinned,
    );
    emit_fused_q8k_quant_phase(
        &mut b,
        smem,
        None,
        act_out_buf,
        lid,
        blk1024,
        c0,
        feed_forward,
        norm,
        pinned,
        None,
    );

    b.finish_with_local_size([HADAMARD_1024_WG_X, 1, 1])
}

/// Emits single-pass fused `PTQ1_0` × `Q8_0` `gate + up + SwiGLU + MulSign + Hadamard(1024) + QuantQ8_0`
/// GPU decode SPIR-V 1.6 words.
///
/// Each workgroup (`local_size_x = 256`, 4 contiguous rows per thread) computes 1,024 `gate` and
/// `up` projections, applies `SwiGLU`, stores the 1,024 intermediate values into `4 KiB` LDS
/// (`[u32; 1024]`), multiplies by optional `±1` signs, runs the 10-stage in-LDS `WHT-1024`, and
/// quantizes directly into 32 `Q8_0` (32-element) blocks ready for `ffn_down`.
///
/// Bindings: `0` read-only coalesced `gate_weights` (`448` `u32`/tile), `1` read-only coalesced
/// `up_weights` (`448` `u32`/tile), `2` read-only `Q8_0` input (`3` `uvec4`/32-elem block),
/// `3` read-only `sign_f32` (`vec4`), `4` writable `Q8_0` output (`u32`, `12` words/32-elem block).
/// Push constants (`4 × u32`): `[feed_forward, blocks_per_row, norm_bits, has_signs]`.
/// Dispatch: `(feed_forward / 1024, 1, 1)`.
#[must_use]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "Matches existing PTQ1_0 shader generator flags (use_sdot, pinned, native_scale, use_subgroup_shuffle)."
)]
pub fn ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode(
    use_sdot: bool,
    pinned: bool,
    native_scale: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(use_sdot, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let act_in_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let sign_buf = b.storage_buffer(3, ElemType::Vec4, AccessMode::ReadOnly);
    let act_out_buf = b.storage_buffer(4, ElemType::U32, AccessMode::ReadWrite);
    let smem = b.workgroup_u32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk1024 = b.load_input_component(wid_vec, 0);

    let feed_forward = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let norm_bits = b.load_push(push_var, 2);
    let has_signs = b.load_push(push_var, 3);
    let norm = b.bitcast(b.f32_t, norm_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c6 = b.const_u32(6);
    let c63 = b.const_u32(63);
    let c448 = b.const_u32(448);
    let c1024 = b.const_u32(1024);

    let elem_base = b.ushl(lid, c2);
    let blk1024_base = b.umul(blk1024, c1024);
    let row_base = b.uadd(blk1024_base, elem_base);
    let rg = b.ushr(row_base, c6);
    let lane_base = b.uand(row_base, c63);
    let rg_tiles = b.umul(rg, blocks_per_row);
    let rg_base = b.umul(rg_tiles, c448);

    let gate_vars: [[u32; 4]; 4] = std::array::from_fn(|_| init_ptq1_lane_vars(&mut b, pinned));
    let up_vars: [[u32; 4]; 4] = std::array::from_fn(|_| init_ptq1_lane_vars(&mut b, pinned));

    b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
        for r in 0_usize..4 {
            let lane_r = if r == 0 {
                lane_base
            } else {
                let off_c = b.const_u32(u32::try_from(r).unwrap_or(0));
                b.uadd(lane_base, off_c)
            };
            let w = load_ptq1_dual_weight_block(b, gate_buf, up_buf, rg_base, lane_r, blk);
            eval_ptq1_q8_0_dual_uvec4_gemv_block(
                b,
                act_in_buf,
                c0,
                &w,
                use_sdot,
                pinned,
                &gate_vars[r],
                &up_vars[r],
            );
        }
    });

    let g_vals = gate_vars.map(|vars| finalize_ptq1_lane_vars(&mut b, &vars, pinned));
    let u_vals = up_vars.map(|vars| finalize_ptq1_lane_vars(&mut b, &vars, pinned));
    emit_fused_swiglu_h1024_epilogue(
        &mut b, smem, sign_buf, lid, blk1024, elem_base, has_signs, g_vals, u_vals, pinned,
    );
    emit_fused_q8_0_quant_phase(
        &mut b,
        smem,
        None,
        act_out_buf,
        lid,
        blk1024,
        c0,
        feed_forward,
        norm,
        pinned,
        native_scale,
        None,
    );

    b.finish_with_local_size([HADAMARD_1024_WG_X, 1, 1])
}

/// Emits intra-workgroup 4-way Split-K fused coalesced `PTQ1_0` × `Q8_0` `gate + up + SwiGLU` GEMV (`(64, 4, 1)`).
///
/// Uses `smem_acc[2 * 64 * 4]` (`2 KiB`) to reduce `gate` and `up` partial sums across `wy`, executing
/// `SwiGLU` on `wy == 0`. Dispatch grid: `(rows.div_ceil(64), tokens, 1)`.
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
#[must_use]
pub fn ptq1_q8_0_gate_up_swiglu_gemv_splitk(
    use_sdot: bool,
    pinned_4lane: bool,
    pinned_swiglu: bool,
) -> Vec<u32> {
    emit_ptq1_q8_0_gate_up_swiglu_gemv(
        use_sdot,
        pinned_4lane,
        pinned_swiglu,
        GateUpGemvDispatch::SplitK,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Streams dual PTQ1_0 gate+up blocks across 4 tokens while sharing every uvec4 activation load."
)]
fn emit_ptq1_q8_0_dual_4tok_stream_block(
    b: &mut ShaderBuilder,
    gate_buf: u32,
    up_buf: u32,
    act_buf: u32,
    wbase: u32,
    blk_act_vec_bases: [u32; 4],
    use_sdot: bool,
    pinned_4lane: bool,
    gate_vars: &[[u32; 4]; 4],
    up_vars: &[[u32; 4]; 4],
) {
    let f_zero = b.const_f32(0.0);
    let i_zero = b.const_i32(0);
    let mut act_scales = [f_zero; 4];
    let mut aw_vecs = [0_u32; 4];
    let mut g_block_sums = [f_zero; 4];
    let mut u_block_sums = [f_zero; 4];
    let mut g_lane_sums = [[i_zero; 4]; 4];
    let mut u_lane_sums = [[i_zero; 4]; 4];
    let mut g_isums = [i_zero; 4];
    let mut u_isums = [i_zero; 4];

    let (g_scale, u_scale) = stream_ptq1_dual_block_by_index(
        b,
        pinned_4lane,
        |b, word_i| load_ptq1_tile_word(b, gate_buf, wbase, word_i),
        |b, word_i| load_ptq1_tile_word(b, up_buf, wbase, word_i),
        |b, word_idx, g_trits, u_trits, g_scale, u_scale| {
            let grp = word_idx / 8;
            let in_grp = word_idx % 8;
            if in_grp == 0 {
                let hdr_off = b.const_u32(u32::try_from(grp * 3).unwrap_or(0));
                let aw0_off = b.const_u32(u32::try_from(grp * 3 + 1).unwrap_or(0));
                for (k, &base) in blk_act_vec_bases.iter().enumerate() {
                    let hdr_idx = b.uadd(base, hdr_off);
                    let hdr_vec = b.load_sb_uvec4(act_buf, hdr_idx);
                    let u = b.composite_extract(b.u32_t, hdr_vec, 0);
                    act_scales[k] = b.bitcast(b.f32_t, u);
                    let aw0_idx = b.uadd(base, aw0_off);
                    aw_vecs[k] = b.load_sb_uvec4(act_buf, aw0_idx);
                }
                if pinned_4lane {
                    g_lane_sums = [[i_zero; 4]; 4];
                    u_lane_sums = [[i_zero; 4]; 4];
                } else {
                    g_isums = [i_zero; 4];
                    u_isums = [i_zero; 4];
                }
            } else if in_grp == 4 {
                let aw1_off = b.const_u32(u32::try_from(grp * 3 + 2).unwrap_or(0));
                for (k, &base) in blk_act_vec_bases.iter().enumerate() {
                    let aw1_idx = b.uadd(base, aw1_off);
                    aw_vecs[k] = b.load_sb_uvec4(act_buf, aw1_idx);
                }
            }

            let lane_idx = word_idx % 4;
            let comp_u32 = u32::try_from(lane_idx).unwrap_or(0);
            let aws = aw_vecs.map(|av| b.composite_extract(b.u32_t, av, comp_u32));

            for (trits, lane_sums, isums) in [
                (g_trits, &mut g_lane_sums, &mut g_isums),
                (u_trits, &mut u_lane_sums, &mut u_isums),
            ] {
                if use_sdot {
                    let packed_w = swar_bias_minus_one(b, trits);
                    for (k, &aw) in aws.iter().enumerate() {
                        let dot = b.sdot_packed(packed_w, aw);
                        if pinned_4lane {
                            lane_sums[k][lane_idx] = b.iadd(lane_sums[k][lane_idx], dot);
                        } else {
                            isums[k] = b.iadd(isums[k], dot);
                        }
                    }
                } else {
                    let w_i32 = unpack_packed_trits_to_i32_weights(b, trits);
                    for (k, &aw) in aws.iter().enumerate() {
                        let dot = portable_dot4_i32_weights(b, w_i32, aw);
                        if pinned_4lane {
                            lane_sums[k][lane_idx] = b.iadd(lane_sums[k][lane_idx], dot);
                        } else {
                            isums[k] = b.iadd(isums[k], dot);
                        }
                    }
                }
            }

            if in_grp == 7 {
                for k in 0_usize..4 {
                    if pinned_4lane {
                        for (w_scale, lane_sum_arr, row_vars) in [
                            (g_scale, &g_lane_sums[k], &gate_vars[k]),
                            (u_scale, &u_lane_sums[k], &up_vars[k]),
                        ] {
                            let d = b.fmul_nc(w_scale, act_scales[k]);
                            for (&lane_var, &sum_val) in row_vars.iter().zip(lane_sum_arr) {
                                let lane_f32 = b.i32_to_f32(sum_val);
                                let prev = b.load_var_f32(lane_var);
                                let next = b.fma(lane_f32, d, prev);
                                b.store_var(lane_var, next);
                            }
                        }
                    } else {
                        let g_sum_f32 = b.i32_to_f32(g_isums[k]);
                        let g_scaled = b.fmul_nc(act_scales[k], g_sum_f32);
                        g_block_sums[k] = b.fadd_nc(g_block_sums[k], g_scaled);

                        let u_sum_f32 = b.i32_to_f32(u_isums[k]);
                        let u_scaled = b.fmul_nc(act_scales[k], u_sum_f32);
                        u_block_sums[k] = b.fadd_nc(u_block_sums[k], u_scaled);
                    }
                }
            }
        },
    );

    if !pinned_4lane {
        for k in 0_usize..4 {
            for (row_vars, &block_sum, w_scale) in [
                (&gate_vars[k], &g_block_sums[k], g_scale),
                (&up_vars[k], &u_block_sums[k], u_scale),
            ] {
                let prev = b.load_var_f32(row_vars[0]);
                let contrib = b.fmul_nc(w_scale, block_sum);
                let next = b.fadd_nc(prev, contrib);
                b.store_var(row_vars[0], next);
            }
        }
    }
}

/// Emits fused coalesced 64-row × 4-token-tiled `PTQ1_0` × `Q8_0` `gate + up + SwiGLU` GEMM SPIR-V 1.6 words.
///
/// Supports multi-tile prefill (`grid.y = tokens.div_ceil(4)` with `tok_base = wg_y * 4`,
/// clamped activation loads, and `tok < tokens` output store predication).
/// Bindings: `0` read-only `gate_weights`, `1` read-only `up_weights`, `2` read-only `act_q8_0`
/// (`3` `uvec4`/32-elem block), `3` writable `output` (`f32`). Dispatch grid: `(rows.div_ceil(64), tokens.div_ceil(4), 1)`.
#[must_use]
pub fn ptq1_q8_0_gate_up_swiglu_4tok_coalesced(
    use_sdot: bool,
    pinned_4lane: bool,
    pinned_swiglu: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let gate_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let up_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let init_lane_grid = |b: &mut ShaderBuilder| {
            let vars: [[u32; 4]; 4] = if pinned_4lane {
                std::array::from_fn(|_| {
                    [
                        b.local_f32_var(),
                        b.local_f32_var(),
                        b.local_f32_var(),
                        b.local_f32_var(),
                    ]
                })
            } else {
                std::array::from_fn(|_| {
                    let v = b.local_f32_var();
                    [v, v, v, v]
                })
            };
            let count = if pinned_4lane { 4 } else { 1 };
            for row_vars in &vars {
                for &var in &row_vars[..count] {
                    b.store_var(var, f_zero);
                }
            }
            vars
        };
        let gate_acc = init_lane_grid(b);
        let up_acc = init_lane_grid(b);

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(6);
        let act_blk_vecs = b.const_u32(12);
        let c63 = b.const_u32(63);
        let c448 = b.const_u32(448);

        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let (tok_clamped, tok_act_vec_bases) =
            clamp_four_token_act_bases(b, tok_base, tokens, act_vecs_per_token);
        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_base = b.umul(rg_tiles, c448);

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            let blk_off = b.umul(blk, c448);
            let tile_base = b.uadd(rg_base, blk_off);
            let wbase = b.uadd(tile_base, lane);
            let blk_act_vec_off = b.umul(blk, act_blk_vecs);
            let blk_act_vec_bases = tok_act_vec_bases.map(|base| b.uadd(base, blk_act_vec_off));

            emit_ptq1_q8_0_dual_4tok_stream_block(
                b,
                gate_buf,
                up_buf,
                act_buf,
                wbase,
                blk_act_vec_bases,
                use_sdot,
                pinned_4lane,
                &gate_acc,
                &up_acc,
            );
        });

        let gate_sums =
            gate_acc.map(|row_vars| finalize_ptq1_lane_vars(b, &row_vars, pinned_4lane));
        let up_sums = up_acc.map(|row_vars| finalize_ptq1_lane_vars(b, &row_vars, pinned_4lane));
        store_4tok_gate_up_swiglu_outputs(
            b,
            &tok_clamped,
            &gate_sums,
            &up_sums,
            out_buf,
            row,
            rows,
            tokens,
            pinned_swiglu,
        );
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares the normalized Sylvester Hadamard butterfly across single-token and batched workgroup grids."
)]
fn emit_hadamard_workgroup_body(
    b: &mut ShaderBuilder,
    in_buf: u32,
    out_buf: u32,
    smem: u32,
    lid: u32,
    blk_idx: u32,
    block_size: u32,
    norm: u32,
) {
    let c1 = b.const_u32(1);
    let c64 = b.const_u32(WORKGROUP_X);
    let blk_base = b.umul(blk_idx, block_size);

    b.emit_for_range(lid, block_size, c64, |b, i| {
        let src_idx = b.uadd(blk_base, i);
        let val = b.load_sb_f32(in_buf, src_idx);
        b.store_wg_f32(smem, i, val);
    });
    b.workgroup_barrier();

    let half_var = b.local_u32_var();
    b.store_var(half_var, c1);
    let pairs = b.ushr(block_size, c1);

    b.emit_while(
        |b| {
            let h = b.load_var_u32(half_var);
            b.u_lt(h, block_size)
        },
        |b| {
            let half = b.load_var_u32(half_var);
            let mask = b.usub(half, c1);
            b.emit_for_range(lid, pairs, c64, |b, p| {
                let lo = b.uand(p, mask);
                let base_p = b.usub(p, lo);
                let hi = b.ushl(base_p, c1);
                let left = b.uor(hi, lo);
                let right = b.uor(left, half);
                let l_val = b.load_wg_f32(smem, left);
                let r_val = b.load_wg_f32(smem, right);
                let sum = b.fadd_nc(l_val, r_val);
                let diff = b.fsub_nc(l_val, r_val);
                b.store_wg_f32(smem, left, sum);
                b.store_wg_f32(smem, right, diff);
            });
            b.workgroup_barrier();
            let next_half = b.ushl(half, c1);
            b.store_var(half_var, next_half);
        },
    );

    b.emit_for_range(lid, block_size, c64, |b, i| {
        let v = b.load_wg_f32(smem, i);
        let scaled = b.fmul_nc(v, norm);
        let dst_idx = b.uadd(blk_base, i);
        b.store_sb_f32(out_buf, dst_idx, scaled);
    });
}

/// Emits normalized Sylvester Hadamard transform SPIR-V 1.6 words for power-of-two blocks `2..=1024`.
///
/// Bindings: `0` read-only `input` (`f32`), `1` writable `output` (`f32`).
/// Push constants (`2 × u32`): `[block_size, norm_bits]`. Dispatch: `(total_elems / block_size, 1, 1)`.
#[must_use]
pub fn ffn_hadamard_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let smem = b.workgroup_f32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk_idx = b.load_input_component(wid_vec, 0);
    let block_size = b.load_push(push_var, 0);
    let norm_bits = b.load_push(push_var, 1);
    let norm = b.bitcast(b.f32_t, norm_bits);

    emit_hadamard_workgroup_body(
        &mut b, in_buf, out_buf, smem, lid, blk_idx, block_size, norm,
    );

    b.finish()
}

/// Emits batched multi-token Sylvester Hadamard transform SPIR-V 1.6 words (`[tokens, cols]`).
///
/// Bindings: `0` read-only `input` (`f32`), `1` writable `output` (`f32`).
/// Push constants (`4 × u32`): `[block_size, norm_bits, blocks_per_tok, tokens]`.
/// Dispatch: `(blocks_per_tok, tokens, 1)`.
#[must_use]
pub fn ffn_hadamard_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 4);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let smem = b.workgroup_f32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk_in_tok = b.load_input_component(wid_vec, 0);
    let tok = b.load_input_component(wid_vec, 1);

    let block_size = b.load_push(push_var, 0);
    let norm_bits = b.load_push(push_var, 1);
    let blocks_per_tok = b.load_push(push_var, 2);
    let tokens = b.load_push(push_var, 3);
    let norm = b.bitcast(b.f32_t, norm_bits);

    let blk_ok = b.u_lt(blk_in_tok, blocks_per_tok);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(blk_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let tok_off = b.umul(tok, blocks_per_tok);
        let blk_idx = b.uadd(tok_off, blk_in_tok);
        emit_hadamard_workgroup_body(b, in_buf, out_buf, smem, lid, blk_idx, block_size, norm);
    });

    b.finish()
}

/// Emits rank-1 `dot(a, b)` reduction SPIR-V 1.6 words writing scalar sum into `out[0]`.
///
/// Bindings: `0` read-only `a` (`f32`), `1` read-only `b` (`f32`), `2` writable `out` (`f32`).
/// Push constants (`1 Ã— u32`): `[count]`. Dispatch: `(1, 1, 1)`.
#[must_use]
pub fn dot_f32_scalar() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let a_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let b_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let smem = b.workgroup_f32_array(WORKGROUP_X);

    let lid_vec = b.local_invocation_id();
    let lid = b.load_input_component(lid_vec, 0);
    let count = b.load_push(push_var, 0);

    let c0 = b.const_u32(0);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let acc_var = b.local_f32_var();
    b.store_var(acc_var, f_zero);

    b.emit_for_range(lid, count, c64, |b, i| {
        let av = b.load_sb_f32(a_buf, i);
        let bv = b.load_sb_f32(b_buf, i);
        let prod = b.fmul_nc(av, bv);
        let prev = b.load_var_f32(acc_var);
        let next = b.fadd_nc(prev, prod);
        b.store_var(acc_var, next);
    });

    let partial = b.load_var_f32(acc_var);
    b.store_wg_f32(smem, lid, partial);
    b.workgroup_barrier();

    for stride in [32_u32, 16, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(lid, sc);
        b.emit_if(active, |b| {
            let oth_idx = b.uadd(lid, sc);
            let cur = b.load_wg_f32(smem, lid);
            let oth = b.load_wg_f32(smem, oth_idx);
            let sm = b.fadd_nc(cur, oth);
            b.store_wg_f32(smem, lid, sm);
        });
        b.workgroup_barrier();
    }

    let is_head = b.u_eq(lid, c0);
    b.emit_if(is_head, |b| {
        let res = b.load_wg_f32(smem, c0);
        b.store_sb_f32(out_buf, c0, res);
    });

    b.finish()
}

/// Emits `#40` Stage 1 (`QK^T` scaled causal scores) SPIR-V 1.6 words.
///
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`f32`), `2` writable `scores` (`f32`).
/// Push constants (`8 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads, head_dim, scale_bits, causal]`.
/// Dispatch: `(ceil(total_seq / 64), num_heads, query_len)`.
#[must_use]
pub fn attn_qk_scores() -> Vec<u32> {
    emit_attn_qk_scores(false)
}

/// Emits `#40` Stage 1 (`QK^T` scaled causal scores) SPIR-V 1.6 words reading packed-FP16 `K`.
///
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`u32`, `2 × f16` via `UnpackHalf2x16`),
/// `2` writable `scores` (`f32`).
/// Push constants (`8 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads, head_dim, scale_bits, causal]`.
/// Dispatch: `(ceil(total_seq / 64), num_heads, query_len)`.
#[must_use]
pub fn attn_qk_scores_f16kv() -> Vec<u32> {
    emit_attn_qk_scores(true)
}

fn emit_attn_qk_scores(f16_kv: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 8);
    let push_var = push_var.unwrap_or(0);
    let q_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let k_elem_ty = if f16_kv { ElemType::U32 } else { ElemType::F32 };
    let k_buf = b.storage_buffer(1, k_elem_ty, AccessMode::ReadOnly);
    let s_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let ki = b.load_input_component(gid, 0);
    let hi = b.load_input_component(gid, 1);
    let qi = b.load_input_component(gid, 2);

    let query_len = b.load_push(push_var, 0);
    let total_seq = b.load_push(push_var, 1);
    let past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let scale_bits = b.load_push(push_var, 6);
    let causal = b.load_push(push_var, 7);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let k_ok = b.u_lt(ki, total_seq);
    let h_ok = b.u_lt(hi, num_heads);
    let q_ok = b.u_lt(qi, query_len);
    let k_and_h_ok = b.logical_and(k_ok, h_ok);
    let in_bounds = b.logical_and(k_and_h_ok, q_ok);

    b.emit_if(in_bounds, |b| {
        let valid_len = attn_valid_len(b, qi, past_len, total_seq, causal);
        let is_valid = b.u_lt(ki, valid_len);
        let qh = b.umul(qi, num_heads);
        let s_row = b.uadd(qh, hi);
        let s_row_seq = b.umul(s_row, total_seq);
        let s_idx = b.uadd(s_row_seq, ki);
        let f_zero = b.const_f32(0.0);

        b.emit_if_else(
            is_valid,
            |b| {
                let gqa = b.udiv(num_heads, num_kv_heads);
                let kv_h = b.udiv(hi, gqa);
                let q_base = b.umul(s_row, head_dim);
                let k_seq_off = b.umul(ki, num_kv_heads);
                let k_row = b.uadd(k_seq_off, kv_h);
                let k_base = b.umul(k_row, head_dim);

                let scaled =
                    emit_dot_qk_row(b, q_buf, q_base, k_buf, k_base, head_dim, scale, f16_kv);
                b.store_sb_f32(s_buf, s_idx, scaled);
            },
            |b| {
                b.store_sb_f32(s_buf, s_idx, f_zero);
            },
        );
    });

    b.finish()
}

/// Emits `#40` Stage 2 (global row softmax with IEEE binary16 rounding) SPIR-V 1.6 words.
///
/// Bindings: `0` read-only `scores` (`f32`), `1` writable `probs` (`f32`).
/// Push constants (`8 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads, head_dim, scale_bits, causal]`.
/// Dispatch: `(1, num_heads, query_len)` with workgroup shared `[f32; 64]`.
#[must_use]
pub fn attn_softmax_f16() -> Vec<u32> {
    attn_softmax_f16_with_subgroup(false)
}

/// Emits `#40` Stage 2 (`Softmax + binary16 probability rounding`) with optional wave64 subgroup shuffle.
#[must_use]
pub fn attn_softmax_f16_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 8);
    let push_var = push_var.unwrap_or(0);
    let scores_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let probs_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let hi = b.load_input_component(wid_vec, 1);
    let qi = b.load_input_component(wid_vec, 2);

    let total_seq = b.load_push(push_var, 1);
    let past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let causal = b.load_push(push_var, 7);

    let valid_len = attn_valid_len(&mut b, qi, past_len, total_seq, causal);
    let qh = b.umul(qi, num_heads);
    let row_head = b.uadd(qh, hi);
    let row_base = b.umul(row_head, total_seq);
    let c64 = b.const_u32(WORKGROUP_X);

    let score0 = b.load_sb_f32(scores_buf, row_base);
    let max_var = b.local_f32_var();
    b.store_var(max_var, score0);
    b.emit_for_range(lid, valid_len, c64, |b, k| {
        let s_idx = b.uadd(row_base, k);
        let s = b.load_sb_f32(scores_buf, s_idx);
        let prev = b.load_var_f32(max_var);
        let next = b.f_max(prev, s);
        b.store_var(max_var, next);
    });
    let my_max = b.load_var_f32(max_var);
    let row_max = emit_wg_reduce_64_val(&mut b, wg_reduce, lid, my_max, true);
    if !b.uses_subgroup_shuffle() {
        b.workgroup_barrier();
    }

    let sum_var = b.local_f32_var();
    let f_zero = b.const_f32(0.0);
    b.store_var(sum_var, f_zero);
    b.emit_for_range(lid, valid_len, c64, |b, k| {
        let s_idx = b.uadd(row_base, k);
        let s = b.load_sb_f32(scores_buf, s_idx);
        let shifted = b.fsub_nc(s, row_max);
        let e = b.f_exp(shifted);
        b.store_sb_f32(probs_buf, s_idx, e);
        let prev = b.load_var_f32(sum_var);
        let next = b.fadd_nc(prev, e);
        b.store_var(sum_var, next);
    });
    let my_sum = b.load_var_f32(sum_var);
    let total_sum = emit_wg_reduce_64_val(&mut b, wg_reduce, lid, my_sum, false);
    let f_one = b.const_f32(1.0);
    let inv_sum = b.fdiv(f_one, total_sum);

    b.emit_for_range(lid, valid_len, c64, |b, k| {
        let idx = b.uadd(row_base, k);
        let e = b.load_sb_f32(probs_buf, idx);
        let raw_p = b.fmul_nc(e, inv_sum);
        let rounded_p = b.round_f16(raw_p);
        b.store_sb_f32(probs_buf, idx, rounded_p);
    });

    let zero_start = b.uadd(valid_len, lid);
    b.emit_for_range(zero_start, total_seq, c64, |b, k| {
        let z_idx = b.uadd(row_base, k);
        b.store_sb_f32(probs_buf, z_idx, f_zero);
    });

    b.finish()
}

/// Emits `#40` Stage 3 (`probs × V` accumulation) SPIR-V 1.6 words.
///
/// Bindings: `0` read-only `probs` (`f32`), `1` read-only `V` (`f32`), `2` writable `out` (`f32`).
/// Push constants (`8 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads, head_dim, scale_bits, causal]`.
/// Dispatch: `(ceil(head_dim / 64), num_heads, query_len)`.
#[must_use]
pub fn attn_pv_accum() -> Vec<u32> {
    emit_attn_pv_accum(false)
}

/// Emits `#40` Stage 3 (`probs × V` accumulation) SPIR-V 1.6 words reading packed-FP16 `V`.
///
/// Bindings: `0` read-only `probs` (`f32`), `1` read-only `V` (`u32`, `2 × f16` via `UnpackHalf2x16`),
/// `2` writable `out` (`f32`).
/// Push constants (`8 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads, head_dim, scale_bits, causal]`.
/// Dispatch: `(ceil(head_dim / 64), num_heads, query_len)`.
#[must_use]
pub fn attn_pv_accum_f16kv() -> Vec<u32> {
    emit_attn_pv_accum(true)
}

fn emit_attn_pv_accum(f16_kv: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 8);
    let push_var = push_var.unwrap_or(0);
    let p_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let v_elem_ty = if f16_kv { ElemType::U32 } else { ElemType::F32 };
    let v_buf = b.storage_buffer(1, v_elem_ty, AccessMode::ReadOnly);
    let o_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let d = b.load_input_component(gid, 0);
    let hi = b.load_input_component(gid, 1);
    let qi = b.load_input_component(gid, 2);

    let query_len = b.load_push(push_var, 0);
    let total_seq = b.load_push(push_var, 1);
    let past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let causal = b.load_push(push_var, 7);

    let d_ok = b.u_lt(d, head_dim);
    let h_ok = b.u_lt(hi, num_heads);
    let q_ok = b.u_lt(qi, query_len);
    let d_and_h_ok = b.logical_and(d_ok, h_ok);
    let in_bounds = b.logical_and(d_and_h_ok, q_ok);

    b.emit_if(in_bounds, |b| {
        let valid_len = attn_valid_len(b, qi, past_len, total_seq, causal);
        let gqa = b.udiv(num_heads, num_kv_heads);
        let kv_h = b.udiv(hi, gqa);
        let qh = b.umul(qi, num_heads);
        let row_head = b.uadd(qh, hi);
        let p_base = b.umul(row_head, total_seq);
        let o_row = b.umul(row_head, head_dim);
        let o_idx = b.uadd(o_row, d);
        let v_kv_stride = b.umul(num_kv_heads, head_dim);
        let v_head_off = b.umul(kv_h, head_dim);
        let v_head_d = b.uadd(v_head_off, d);

        let acc_var = b.local_f32_var();
        let f_zero = b.const_f32(0.0);
        b.store_var(acc_var, f_zero);

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        b.emit_for_range(c0, valid_len, c1, |b, k| {
            let p_idx = b.uadd(p_base, k);
            let p = b.load_sb_f32(p_buf, p_idx);
            let k_stride = b.umul(k, v_kv_stride);
            let v_idx = b.uadd(k_stride, v_head_d);
            let vv = emit_load_kv_f32(b, v_buf, v_idx, f16_kv);
            let prod = b.fmul_nc(p, vv);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc_var, next);
        });

        let out_v = b.load_var_f32(acc_var);
        b.store_sb_f32(o_buf, o_idx, out_v);
    });

    b.finish()
}

fn emit_wg_reduce_64_val(
    b: &mut ShaderBuilder,
    wg_reduce: Option<u32>,
    lid: u32,
    val: u32,
    is_max: bool,
) -> u32 {
    if b.uses_subgroup_shuffle() {
        let c0 = b.const_u32(0);
        let mut cur = val;
        for mask in [32_u32, 16, 8, 4, 2, 1] {
            let other = b.subgroup_shuffle_xor(b.f32_t, cur, mask);
            cur = if is_max {
                b.f_max(cur, other)
            } else {
                b.fadd_nc(cur, other)
            };
        }
        return b.subgroup_shuffle(b.f32_t, cur, c0);
    }
    let wg = wg_reduce.unwrap_or(0);
    b.store_wg_f32(wg, lid, val);
    b.workgroup_barrier();
    emit_wg_reduce_64(b, wg, lid, is_max)
}

fn emit_wg_reduce_64(b: &mut ShaderBuilder, wg_reduce: u32, lid: u32, is_max: bool) -> u32 {
    for stride in [32_u32, 16, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(lid, sc);
        b.emit_if(active, |b| {
            let other_idx = b.uadd(lid, sc);
            let other = b.load_wg_f32(wg_reduce, other_idx);
            let cur = b.load_wg_f32(wg_reduce, lid);
            let reduced = if is_max {
                b.f_max(cur, other)
            } else {
                b.fadd_nc(cur, other)
            };
            b.store_wg_f32(wg_reduce, lid, reduced);
        });
        b.workgroup_barrier();
    }
    let c0 = b.const_u32(0);
    b.load_wg_f32(wg_reduce, c0)
}

/// Emits `#40` single-dispatch fused attention with shared-memory binary16 probability rounding.
///
/// Requires `total_seq <= 512` (`2304` bytes of workgroup shared storage).
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`f32`), `2` read-only `V` (`f32`),
/// `3` writable `out` (`f32`).
/// Dispatch: `(1, num_heads, query_len)`.
#[must_use]
pub fn attn_fused_f16prob() -> Vec<u32> {
    emit_attn_fused_f16prob(false, false)
}

/// Emits `#40` single-dispatch fused attention with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn attn_fused_f16prob_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    emit_attn_fused_f16prob(false, use_subgroup_shuffle)
}

/// Emits `#40` single-dispatch fused attention reading packed-FP16 `K` and `V` directly via `UnpackHalf2x16`.
///
/// Requires `total_seq <= 512` (`2304` bytes of workgroup shared storage).
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`u32`), `2` read-only `V` (`u32`),
/// `3` writable `out` (`f32`).
/// Dispatch: `(1, num_heads, query_len)`.
#[must_use]
pub fn attn_fused_f16prob_f16kv() -> Vec<u32> {
    emit_attn_fused_f16prob(true, false)
}

/// Emits `#40` single-dispatch fused `FP16`-KV attention with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn attn_fused_f16prob_f16kv_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    emit_attn_fused_f16prob(true, use_subgroup_shuffle)
}

fn emit_attn_fused_f16prob(f16_kv: bool, use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 8);
    let push_var = push_var.unwrap_or(0);
    let q_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let kv_elem_ty = if f16_kv { ElemType::U32 } else { ElemType::F32 };
    let k_buf = b.storage_buffer(1, kv_elem_ty, AccessMode::ReadOnly);
    let v_buf = b.storage_buffer(2, kv_elem_ty, AccessMode::ReadOnly);
    let o_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let wg_scores = b.workgroup_f32_array(512);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let hi = b.load_input_component(wid_vec, 1);
    let qi = b.load_input_component(wid_vec, 2);

    let total_seq = b.load_push(push_var, 1);
    let past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let scale_bits = b.load_push(push_var, 6);
    let causal = b.load_push(push_var, 7);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let valid_len = attn_valid_len(&mut b, qi, past_len, total_seq, causal);
    let gqa = b.udiv(num_heads, num_kv_heads);
    let kv_h = b.udiv(hi, gqa);
    let qh = b.umul(qi, num_heads);
    let row_head = b.uadd(qh, hi);
    let q_base = b.umul(row_head, head_dim);
    let o_base = q_base;
    let kv_stride = b.umul(num_kv_heads, head_dim);
    let kv_head_off = b.umul(kv_h, head_dim);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);

    b.emit_for_range(lid, valid_len, c64, |b, k| {
        let k_off = b.umul(k, kv_stride);
        let k_base = b.uadd(k_off, kv_head_off);
        let s = emit_dot_qk_row(b, q_buf, q_base, k_buf, k_base, head_dim, scale, f16_kv);
        b.store_wg_f32(wg_scores, k, s);
    });
    b.workgroup_barrier();

    let s0 = b.load_wg_f32(wg_scores, c0);
    let max_var = b.local_f32_var();
    b.store_var(max_var, s0);
    b.emit_for_range(lid, valid_len, c64, |b, k| {
        let s = b.load_wg_f32(wg_scores, k);
        let prev = b.load_var_f32(max_var);
        let next = b.f_max(prev, s);
        b.store_var(max_var, next);
    });
    let my_max = b.load_var_f32(max_var);
    let row_max = emit_wg_reduce_64_val(&mut b, wg_reduce, lid, my_max, true);
    if !b.uses_subgroup_shuffle() {
        b.workgroup_barrier();
    }

    let sum_var = b.local_f32_var();
    b.store_var(sum_var, f_zero);
    b.emit_for_range(lid, valid_len, c64, |b, k| {
        let s = b.load_wg_f32(wg_scores, k);
        let shifted = b.fsub_nc(s, row_max);
        let e = b.f_exp(shifted);
        b.store_wg_f32(wg_scores, k, e);
        let prev = b.load_var_f32(sum_var);
        let next = b.fadd_nc(prev, e);
        b.store_var(sum_var, next);
    });
    let my_sum = b.load_var_f32(sum_var);
    let f_one = b.const_f32(1.0);
    let denom = emit_wg_reduce_64_val(&mut b, wg_reduce, lid, my_sum, false);
    let inv_sum = b.fdiv(f_one, denom);
    if !b.uses_subgroup_shuffle() {
        b.workgroup_barrier();
    }

    b.emit_for_range(lid, valid_len, c64, |b, k| {
        let e = b.load_wg_f32(wg_scores, k);
        let raw_p = b.fmul_nc(e, inv_sum);
        let rounded_p = b.round_f16(raw_p);
        b.store_wg_f32(wg_scores, k, rounded_p);
    });
    b.workgroup_barrier();

    b.emit_for_range(lid, head_dim, c64, |b, d| {
        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);
        let v_head_d = b.uadd(kv_head_off, d);
        b.emit_for_range(c0, valid_len, c1, |b, k| {
            let p = b.load_wg_f32(wg_scores, k);
            let k_off = b.umul(k, kv_stride);
            let v_idx = b.uadd(k_off, v_head_d);
            let vv = emit_load_kv_f32(b, v_buf, v_idx, f16_kv);
            let prod = b.fmul_nc(p, vv);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc_var, next);
        });
        let out_v = b.load_var_f32(acc_var);
        let out_idx = b.uadd(o_base, d);
        b.store_sb_f32(o_buf, out_idx, out_v);
    });

    b.finish()
}

/// GQA query-to-KV head ratio handled per workgroup by [`attn_fused_gqa_prefill_f16kv`].
pub const ATTN_FUSED_GQA6_RATIO: u32 = 6;

/// Maximum `total_seq` supported by [`attn_fused_gqa_prefill_f16kv`].
pub const ATTN_FUSED_GQA6_MAX_TOTAL_SEQ: u32 = 512;

/// Workgroup shared-memory bytes reserved by [`attn_fused_gqa_prefill_f16kv`].
///
/// Reserves `6 * 512` `f32` score slots plus `6 * 64` `f32` reduction slots (`13_824` bytes,
/// fitting inside the `16_384`-byte half-occupancy budget on Adreno X1/X2).
pub const ATTN_FUSED_GQA6_SHARED_MEMORY_BYTES: u32 =
    (ATTN_FUSED_GQA6_RATIO * ATTN_FUSED_GQA6_MAX_TOTAL_SEQ + ATTN_FUSED_GQA6_RATIO * WORKGROUP_X)
        * 4;

#[derive(Clone, Copy)]
struct Gqa6Context {
    q_buf: u32,
    k_buf: u32,
    v_buf: u32,
    o_buf: u32,
    wg_scores: u32,
    wg_reduce: Option<u32>,
    lid: u32,
    valid_len: u32,
    kv_stride: u32,
    kv_head_off: u32,
    head_dim: u32,
    scale: u32,
    q_bases: [u32; 6],
    score_bases: [u32; 6],
    reduce_bases: [u32; 6],
    acc_vars: [u32; 6],
}

fn emit_gqa_reduce_n_vals<const N: usize>(
    b: &mut ShaderBuilder,
    wg_reduce: Option<u32>,
    reduce_bases: &[u32; N],
    lid: u32,
    vals: [u32; N],
    is_max: bool,
) -> [u32; N] {
    if b.uses_subgroup_shuffle() {
        let c0 = b.const_u32(0);
        return vals.map(|mut cur| {
            for mask in [32_u32, 16, 8, 4, 2, 1] {
                let other = b.subgroup_shuffle_xor(b.f32_t, cur, mask);
                cur = if is_max {
                    b.f_max(cur, other)
                } else {
                    b.fadd_nc(cur, other)
                };
            }
            b.subgroup_shuffle(b.f32_t, cur, c0)
        });
    }
    let wg = wg_reduce.unwrap_or(0);
    for (&r_base, &val) in reduce_bases.iter().zip(&vals) {
        let r_idx = b.uadd(r_base, lid);
        b.store_wg_f32(wg, r_idx, val);
    }
    b.workgroup_barrier();
    let out = emit_gqa_wg_reduce_n(b, wg, reduce_bases, lid, is_max);
    b.workgroup_barrier();
    out
}

fn emit_gqa_wg_reduce_n<const N: usize>(
    b: &mut ShaderBuilder,
    wg_reduce: u32,
    reduce_bases: &[u32; N],
    lid: u32,
    is_max: bool,
) -> [u32; N] {
    for stride in [32_u32, 16, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(lid, sc);
        b.emit_if(active, |b| {
            let other_lane = b.uadd(lid, sc);
            for &r_base in reduce_bases {
                let cur_idx = b.uadd(r_base, lid);
                let other_idx = b.uadd(r_base, other_lane);
                let other = b.load_wg_f32(wg_reduce, other_idx);
                let cur = b.load_wg_f32(wg_reduce, cur_idx);
                let reduced = if is_max {
                    b.f_max(cur, other)
                } else {
                    b.fadd_nc(cur, other)
                };
                b.store_wg_f32(wg_reduce, cur_idx, reduced);
            }
        });
        b.workgroup_barrier();
    }
    reduce_bases.map(|r_base| b.load_wg_f32(wg_reduce, r_base))
}

fn emit_gqa6_reduce_64_vals(
    b: &mut ShaderBuilder,
    wg_reduce: Option<u32>,
    reduce_bases: &[u32; 6],
    lid: u32,
    vals: [u32; 6],
    is_max: bool,
) -> [u32; 6] {
    emit_gqa_reduce_n_vals(b, wg_reduce, reduce_bases, lid, vals, is_max)
}

fn emit_gqa6_qk_phase(b: &mut ShaderBuilder, ctx: &Gqa6Context) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c64 = b.const_u32(WORKGROUP_X);
    let c_even_mask = b.const_u32(!1_u32);
    let f_zero = b.const_f32(0.0);

    b.emit_for_range(ctx.lid, ctx.valid_len, c64, |b, k| {
        for &acc_var in &ctx.acc_vars {
            b.store_var(acc_var, f_zero);
        }
        let k_off = b.umul(k, ctx.kv_stride);
        let k_base = b.uadd(k_off, ctx.kv_head_off);
        let k_odd_bit = b.uand(k_base, c1);
        let k_even_aligned = b.u_eq(k_odd_bit, c0);
        let even_end = b.uand(ctx.head_dim, c_even_mask);

        b.emit_if_else(
            k_even_aligned,
            |b| {
                b.emit_for_range(c0, even_end, c2, |b, d| {
                    let k_elem0 = b.uadd(k_base, d);
                    let k_word = b.ushr(k_elem0, c1);
                    let packed = b.load_sb_u32(ctx.k_buf, k_word);
                    let (k0, k1) = b.unpack_half_pair(packed);
                    for (&q_base, &acc_var) in ctx.q_bases.iter().zip(ctx.acc_vars.iter()) {
                        let q_idx0 = b.uadd(q_base, d);
                        let q_idx1 = b.uadd(q_idx0, c1);
                        let q0 = b.load_sb_f32(ctx.q_buf, q_idx0);
                        let q1 = b.load_sb_f32(ctx.q_buf, q_idx1);
                        let prod0 = b.fmul_nc(q0, k0);
                        let acc0 = b.load_var_f32(acc_var);
                        let acc1 = b.fadd_nc(acc0, prod0);
                        let prod1 = b.fmul_nc(q1, k1);
                        let acc2 = b.fadd_nc(acc1, prod1);
                        b.store_var(acc_var, acc2);
                    }
                });
                let has_tail = b.u_lt(even_end, ctx.head_dim);
                b.emit_if(has_tail, |b| {
                    let k_elem = b.uadd(k_base, even_end);
                    let kv = emit_load_kv_f32(b, ctx.k_buf, k_elem, true);
                    for (&q_base, &acc_var) in ctx.q_bases.iter().zip(ctx.acc_vars.iter()) {
                        let q_idx = b.uadd(q_base, even_end);
                        let qv = b.load_sb_f32(ctx.q_buf, q_idx);
                        let prod = b.fmul_nc(qv, kv);
                        let prev = b.load_var_f32(acc_var);
                        let next = b.fadd_nc(prev, prod);
                        b.store_var(acc_var, next);
                    }
                });
            },
            |b| {
                b.emit_for_range(c0, ctx.head_dim, c1, |b, d| {
                    let k_elem = b.uadd(k_base, d);
                    let kv = emit_load_kv_f32(b, ctx.k_buf, k_elem, true);
                    for (&q_base, &acc_var) in ctx.q_bases.iter().zip(ctx.acc_vars.iter()) {
                        let q_idx = b.uadd(q_base, d);
                        let qv = b.load_sb_f32(ctx.q_buf, q_idx);
                        let prod = b.fmul_nc(qv, kv);
                        let prev = b.load_var_f32(acc_var);
                        let next = b.fadd_nc(prev, prod);
                        b.store_var(acc_var, next);
                    }
                });
            },
        );

        for (&acc_var, &s_base) in ctx.acc_vars.iter().zip(ctx.score_bases.iter()) {
            let acc_v = b.load_var_f32(acc_var);
            let s = b.fmul_nc(ctx.scale, acc_v);
            let ws_idx = b.uadd(s_base, k);
            b.store_wg_f32(ctx.wg_scores, ws_idx, s);
        }
    });
    b.workgroup_barrier();
}

fn emit_gqa6_softmax_phase(b: &mut ShaderBuilder, ctx: &Gqa6Context) {
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);

    for (&s_base, &acc_var) in ctx.score_bases.iter().zip(ctx.acc_vars.iter()) {
        let s0 = b.load_wg_f32(ctx.wg_scores, s_base);
        b.store_var(acc_var, s0);
    }
    b.emit_for_range(ctx.lid, ctx.valid_len, c64, |b, k| {
        for (&s_base, &acc_var) in ctx.score_bases.iter().zip(ctx.acc_vars.iter()) {
            let ws_idx = b.uadd(s_base, k);
            let s = b.load_wg_f32(ctx.wg_scores, ws_idx);
            let prev = b.load_var_f32(acc_var);
            let next = b.f_max(prev, s);
            b.store_var(acc_var, next);
        }
    });
    let max_vals = ctx.acc_vars.map(|acc_var| b.load_var_f32(acc_var));
    let row_max =
        emit_gqa6_reduce_64_vals(b, ctx.wg_reduce, &ctx.reduce_bases, ctx.lid, max_vals, true);

    for &acc_var in &ctx.acc_vars {
        b.store_var(acc_var, f_zero);
    }
    b.emit_for_range(ctx.lid, ctx.valid_len, c64, |b, k| {
        for ((&s_base, &acc_var), &head_max) in ctx
            .score_bases
            .iter()
            .zip(ctx.acc_vars.iter())
            .zip(row_max.iter())
        {
            let ws_idx = b.uadd(s_base, k);
            let s = b.load_wg_f32(ctx.wg_scores, ws_idx);
            let shifted = b.fsub_nc(s, head_max);
            let e = b.f_exp(shifted);
            b.store_wg_f32(ctx.wg_scores, ws_idx, e);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, e);
            b.store_var(acc_var, next);
        }
    });
    let sum_vals = ctx.acc_vars.map(|acc_var| b.load_var_f32(acc_var));
    let denom = emit_gqa6_reduce_64_vals(
        b,
        ctx.wg_reduce,
        &ctx.reduce_bases,
        ctx.lid,
        sum_vals,
        false,
    );
    let inv_sum = denom.map(|d| b.fdiv(f_one, d));

    b.emit_for_range(ctx.lid, ctx.valid_len, c64, |b, k| {
        for (&s_base, &head_inv) in ctx.score_bases.iter().zip(inv_sum.iter()) {
            let ws_idx = b.uadd(s_base, k);
            let e = b.load_wg_f32(ctx.wg_scores, ws_idx);
            let raw_p = b.fmul_nc(e, head_inv);
            let rounded_p = b.round_f16(raw_p);
            b.store_wg_f32(ctx.wg_scores, ws_idx, rounded_p);
        }
    });
    b.workgroup_barrier();
}

fn emit_gqa6_pv_phase(b: &mut ShaderBuilder, ctx: &Gqa6Context) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);

    b.emit_for_range(ctx.lid, ctx.head_dim, c64, |b, d| {
        for &acc_var in &ctx.acc_vars {
            b.store_var(acc_var, f_zero);
        }
        let v_head_d = b.uadd(ctx.kv_head_off, d);
        b.emit_for_range(c0, ctx.valid_len, c1, |b, k| {
            let k_off = b.umul(k, ctx.kv_stride);
            let v_idx = b.uadd(k_off, v_head_d);
            let vv = emit_load_kv_f32(b, ctx.v_buf, v_idx, true);
            for (&s_base, &acc_var) in ctx.score_bases.iter().zip(ctx.acc_vars.iter()) {
                let p_idx = b.uadd(s_base, k);
                let p = b.load_wg_f32(ctx.wg_scores, p_idx);
                let prod = b.fmul_nc(p, vv);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, prod);
                b.store_var(acc_var, next);
            }
        });
        for (&o_base, &acc_var) in ctx.q_bases.iter().zip(ctx.acc_vars.iter()) {
            let out_v = b.load_var_f32(acc_var);
            let out_idx = b.uadd(o_base, d);
            b.store_sb_f32(ctx.o_buf, out_idx, out_v);
        }
    });
}

/// Emits GQA-grouped (`6:1`) fused prefill attention SPIR-V 1.6 words for packed-FP16 `K` and `V`.
///
/// One `[64, 1, 1]` workgroup computes all `6` query heads sharing one `(kv_head, query_token)`
/// pair, loading each packed `K`/`V` vector once and reusing it across all 6 query heads with
/// fused workgroup reductions (`13_824` bytes shared storage, `total_seq <= 512`, `f16` probability
/// rounding matching [`attn_fused_f16prob_f16kv`]).
///
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`u32`), `2` read-only `V` (`u32`),
/// `3` writable `out` (`f32`). Push constants (`8 x u32`): `[query_len, total_seq, past_len,
/// num_heads, num_kv_heads, head_dim, scale_bits, causal]`.
/// Dispatch: `(1, num_kv_heads, query_len)` with `num_heads == num_kv_heads * 6`.
#[must_use]
pub fn attn_fused_gqa_prefill_f16kv() -> Vec<u32> {
    attn_fused_gqa_prefill_f16kv_with_subgroup(false)
}

/// Emits GQA-grouped (`6:1`) fused prefill attention with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn attn_fused_gqa_prefill_f16kv_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 8);
    let push_var = push_var.unwrap_or(0);
    let q_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let k_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let v_buf = b.storage_buffer(2, ElemType::U32, AccessMode::ReadOnly);
    let o_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let wg_scores = b.workgroup_f32_array(ATTN_FUSED_GQA6_RATIO * ATTN_FUSED_GQA6_MAX_TOTAL_SEQ);
    let wg_reduce =
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(ATTN_FUSED_GQA6_RATIO * WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let kv_h = b.load_input_component(wid_vec, 1);
    let qi = b.load_input_component(wid_vec, 2);

    let total_seq = b.load_push(push_var, 1);
    let past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let scale_bits = b.load_push(push_var, 6);
    let causal = b.load_push(push_var, 7);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let valid_len = attn_valid_len(&mut b, qi, past_len, total_seq, causal);
    let c6 = b.const_u32(ATTN_FUSED_GQA6_RATIO);
    let h_group_start = b.umul(kv_h, c6);
    let qh = b.umul(qi, num_heads);
    let group_row_base = b.uadd(qh, h_group_start);

    let q_bases = [0_u32, 1, 2, 3, 4, 5].map(|g| {
        let g_c = b.const_u32(g);
        let row_head = b.uadd(group_row_base, g_c);
        b.umul(row_head, head_dim)
    });
    let score_bases =
        [0_u32, 1, 2, 3, 4, 5].map(|g| b.const_u32(g * ATTN_FUSED_GQA6_MAX_TOTAL_SEQ));
    let reduce_bases = [0_u32, 1, 2, 3, 4, 5].map(|g| b.const_u32(g * WORKGROUP_X));
    let acc_vars = [0_u8; 6].map(|_| b.local_f32_var());

    let kv_stride = b.umul(num_kv_heads, head_dim);
    let kv_head_off = b.umul(kv_h, head_dim);

    let ctx = Gqa6Context {
        q_buf,
        k_buf,
        v_buf,
        o_buf,
        wg_scores,
        wg_reduce,
        lid,
        valid_len,
        kv_stride,
        kv_head_off,
        head_dim,
        scale,
        q_bases,
        score_bases,
        reduce_bases,
        acc_vars,
    };

    emit_gqa6_qk_phase(&mut b, &ctx);
    emit_gqa6_softmax_phase(&mut b, &ctx);
    emit_gqa6_pv_phase(&mut b, &ctx);

    b.finish()
}

/// Shared memory used per workgroup by coalesced GQA-6 `FlashAttention-2` / `FlashDecoding` (`6 * 64 * 4`).
pub const ATTN_FLASH_GQA6_SHARED_MEMORY_BYTES: u32 = 6 * WORKGROUP_X * 4;

/// Query tile size (`BQ = 4`) for the multi-query `FlashAttention` GQA-6 prefill shader.
pub const ATTN_FLASH_GQA6_BQ4_Q_TILE: u32 = 4;

/// Number of X workgroups splitting the 6 GQA query heads into GQA-3 per workgroup (`2 × 3 = 6`).
pub const ATTN_FLASH_GQA6_BQ4_HEAD_SPLITS: u32 = 2;

const ATTN_FLASH_GQA6_BQ4_HEADS_PER_WG: u32 =
    ATTN_FUSED_GQA6_RATIO / ATTN_FLASH_GQA6_BQ4_HEAD_SPLITS;
const ATTN_FLASH_GQA6_BQ4_BK: u32 = 16;
const ATTN_FLASH_GQA6_BQ4_SMEM_KV_UVEC4S: u32 = ATTN_FLASH_GQA6_BQ4_BK * 32;
const ATTN_FLASH_GQA6_BQ4_SMEM_PROBS_F32S: u32 =
    ATTN_FLASH_GQA6_BQ4_Q_TILE * ATTN_FLASH_GQA6_BQ4_HEADS_PER_WG * ATTN_FLASH_GQA6_BQ4_BK;

/// Shared memory used per workgroup by `BQ = 4`, GQA-3/wave `FlashAttention-2` prefill with subgroup shuffle (`8_192` bytes).
pub const ATTN_FLASH_GQA6_BQ4_SHARED_MEMORY_BYTES: u32 = ATTN_FLASH_GQA6_BQ4_SMEM_KV_UVEC4S * 16;

/// Returns shared memory bytes required by `attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup`.
#[must_use]
pub const fn attn_flash_gqa6_bq4_shared_memory_bytes(use_subgroup_shuffle: bool) -> u32 {
    if use_subgroup_shuffle {
        ATTN_FLASH_GQA6_BQ4_SHARED_MEMORY_BYTES
    } else {
        ATTN_FLASH_GQA6_BQ4_SHARED_MEMORY_BYTES
            + ATTN_FLASH_GQA6_BQ4_SMEM_PROBS_F32S * 4
            + ATTN_FLASH_GQA6_BQ4_Q_TILE * ATTN_FLASH_GQA6_BQ4_HEADS_PER_WG * WORKGROUP_X * 4
    }
}

/// Maximum Split-K partitions used by GQA-6 `FlashDecoding` for single-token decode.
pub const ATTN_FLASH_GQA6_MAX_DECODE_SPLITS: u32 = 32;

/// Maximum query token count handled by [`attn_flash_gqa6_verify_splitk_f16kv_with_subgroup`].
pub const ATTN_FLASH_GQA6_MAX_VERIFY_TOKENS: u32 = 8;

struct FlashGqa6Context {
    k_buf: u32,
    v_buf: u32,
    smem_probs: u32,
    wg_reduce: Option<u32>,
    lid: u32,
    half_dim: u32,
    kv_word_stride: u32,
    kv_head_word_off: u32,
    scale: u32,
    q_regs: [[u32; 4]; 6],
    o_vars: [[u32; 4]; 6],
    m_vars: [u32; 6],
    l_vars: [u32; 6],
    score_vars: [u32; 6],
}

fn emit_flash_gqa6_load_kv_4elems(
    b: &mut ShaderBuilder,
    buf: u32,
    word_base: u32,
    lid: u32,
    half_dim: u32,
) -> [u32; 4] {
    let f_zero = b.const_f32(0.0);
    let c64 = b.const_u32(WORKGROUP_X);
    let mut out = [f_zero; 4];
    for p in 0_u32..2 {
        let word_off = if p == 0 { lid } else { b.uadd(lid, c64) };
        let v0 = b.local_f32_var();
        let v1 = b.local_f32_var();
        b.store_var(v0, f_zero);
        b.store_var(v1, f_zero);
        let in_dim = b.u_lt(word_off, half_dim);
        b.emit_if(in_dim, |b| {
            let idx = b.uadd(word_base, word_off);
            let packed = b.load_sb_u32(buf, idx);
            let (e0, e1) = b.unpack_half_pair(packed);
            b.store_var(v0, e0);
            b.store_var(v1, e1);
        });
        let base_idx = usize::try_from(p * 2).unwrap_or(0);
        out[base_idx] = b.load_var_f32(v0);
        out[base_idx + 1] = b.load_var_f32(v1);
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits tiled QK^T, online softmax rescaling, and PV accumulation across a K range."
)]
fn emit_flash_gqa6_tile_range(
    b: &mut ShaderBuilder,
    ctx: &FlashGqa6Context,
    k_begin: u32,
    k_end: u32,
) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_neg_inf = b.const_f32(-1e38_f32);
    let reduce_bases = [0_u32, 1, 2, 3, 4, 5].map(|g| b.const_u32(g * WORKGROUP_X));
    let score_bases = [0_u32, 1, 2, 3, 4, 5].map(|g| b.const_u32(g * WORKGROUP_X));

    b.emit_for_range(k_begin, k_end, c64, |b, k_start| {
        let rem = b.usub(k_end, k_start);
        let rem_lt64 = b.u_lt(rem, c64);
        let tile_len = b.select(b.u32_t, rem_lt64, rem, c64);
        let is_first_tile = b.u_eq(k_start, k_begin);

        for &sv in &ctx.score_vars {
            b.store_var(sv, f_neg_inf);
        }

        // Phase 1: Coalesced QK^T across 64 lanes with subgroup shuffle reduction.
        b.emit_for_range(c0, tile_len, c1, |b, tk| {
            let k_idx = b.uadd(k_start, tk);
            let k_off = b.umul(k_idx, ctx.kv_word_stride);
            let k_word_base = b.uadd(k_off, ctx.kv_head_word_off);
            let k_vals =
                emit_flash_gqa6_load_kv_4elems(b, ctx.k_buf, k_word_base, ctx.lid, ctx.half_dim);

            let partials = ctx.q_regs.map(|qr| {
                let p0 = b.fmul_nc(qr[0], k_vals[0]);
                let p1 = b.fmul_nc(qr[1], k_vals[1]);
                let p2 = b.fmul_nc(qr[2], k_vals[2]);
                let p3 = b.fmul_nc(qr[3], k_vals[3]);
                let s01 = b.fadd_nc(p0, p1);
                let s23 = b.fadd_nc(p2, p3);
                b.fadd_nc(s01, s23)
            });
            let dots =
                emit_gqa6_reduce_64_vals(b, ctx.wg_reduce, &reduce_bases, ctx.lid, partials, false);
            if b.uses_subgroup_shuffle() {
                let is_my_tk = b.u_eq(ctx.lid, tk);
                b.emit_if(is_my_tk, |b| {
                    for (&dot, &sv) in dots.iter().zip(&ctx.score_vars) {
                        let scaled = b.fmul_nc(dot, ctx.scale);
                        b.store_var(sv, scaled);
                    }
                });
            } else {
                let is_t0 = b.u_eq(ctx.lid, c0);
                b.emit_if(is_t0, |b| {
                    for (&dot, &s_base) in dots.iter().zip(&score_bases) {
                        let scaled = b.fmul_nc(dot, ctx.scale);
                        let dst = b.uadd(s_base, tk);
                        b.store_wg_f32(ctx.smem_probs, dst, scaled);
                    }
                });
            }
        });

        if !b.uses_subgroup_shuffle() {
            b.workgroup_barrier();
        }

        // Phase 2: Online Softmax across the 64-token tile.
        let active_tk = b.u_lt(ctx.lid, tile_len);
        let raw_scores = if b.uses_subgroup_shuffle() {
            ctx.score_vars.map(|sv| {
                let s = b.load_var_f32(sv);
                b.select(b.f32_t, active_tk, s, f_neg_inf)
            })
        } else {
            score_bases.map(|s_base| {
                let s_idx = b.uadd(s_base, ctx.lid);
                let loaded = b.load_wg_f32(ctx.smem_probs, s_idx);
                b.select(b.f32_t, active_tk, loaded, f_neg_inf)
            })
        };

        let tile_max =
            emit_gqa6_reduce_64_vals(b, ctx.wg_reduce, &reduce_bases, ctx.lid, raw_scores, true);

        let mut alphas = [f_zero; 6];
        let mut new_maxs = [f_neg_inf; 6];
        let mut exps = [f_zero; 6];
        for g in 0_usize..6 {
            let m_old = b.load_var_f32(ctx.m_vars[g]);
            let max_cand = b.f_max(m_old, tile_max[g]);
            let m_new = b.select(b.f32_t, is_first_tile, tile_max[g], max_cand);
            new_maxs[g] = m_new;
            let diff_m = b.fsub_nc(m_old, m_new);
            let alpha_raw = b.f_exp(diff_m);
            let alpha = b.select(b.f32_t, is_first_tile, f_zero, alpha_raw);
            alphas[g] = alpha;

            let shifted = b.fsub_nc(raw_scores[g], m_new);
            let e_raw = b.f_exp(shifted);
            let e = b.select(b.f32_t, active_tk, e_raw, f_zero);
            exps[g] = e;
            let dst = b.uadd(score_bases[g], ctx.lid);
            b.store_wg_f32(ctx.smem_probs, dst, e);
        }

        let tile_sum =
            emit_gqa6_reduce_64_vals(b, ctx.wg_reduce, &reduce_bases, ctx.lid, exps, false);
        for g in 0_usize..6 {
            b.store_var(ctx.m_vars[g], new_maxs[g]);
            let l_old = b.load_var_f32(ctx.l_vars[g]);
            let l_scaled = b.fmul_nc(l_old, alphas[g]);
            let l_new = b.fadd_nc(l_scaled, tile_sum[g]);
            b.store_var(ctx.l_vars[g], l_new);
            for &ov in &ctx.o_vars[g] {
                let cur_o = b.load_var_f32(ov);
                let rescaled = b.fmul_nc(cur_o, alphas[g]);
                b.store_var(ov, rescaled);
            }
        }
        b.workgroup_barrier();

        // Phase 3: Coalesced PV accumulation across the 64-token tile.
        b.emit_for_range(c0, tile_len, c1, |b, tk| {
            let k_idx = b.uadd(k_start, tk);
            let v_off = b.umul(k_idx, ctx.kv_word_stride);
            let v_word_base = b.uadd(v_off, ctx.kv_head_word_off);
            let v_vals =
                emit_flash_gqa6_load_kv_4elems(b, ctx.v_buf, v_word_base, ctx.lid, ctx.half_dim);

            for g in 0_usize..6 {
                let p_idx = b.uadd(score_bases[g], tk);
                let p = b.load_wg_f32(ctx.smem_probs, p_idx);
                for (&ov, &vv) in ctx.o_vars[g].iter().zip(&v_vals) {
                    let prod = b.fmul_nc(p, vv);
                    let prev = b.load_var_f32(ov);
                    let next = b.fadd_nc(prev, prod);
                    b.store_var(ov, next);
                }
            }
        });

        let next_start = b.uadd(k_start, c64);
        let has_more = b.u_lt(next_start, k_end);
        b.emit_if(has_more, |b| {
            b.workgroup_barrier();
        });
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Initializes shared GQA-6 FlashAttention context from SPIR-V buffer and uniform inputs."
)]
fn build_flash_gqa6_context(
    b: &mut ShaderBuilder,
    q_buf: u32,
    k_buf: u32,
    v_buf: u32,
    smem_probs: u32,
    wg_reduce: Option<u32>,
    lid: u32,
    kv_h: u32,
    qi: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    scale: u32,
) -> FlashGqa6Context {
    let c1 = b.const_u32(1);
    let c6 = b.const_u32(ATTN_FUSED_GQA6_RATIO);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_neg_inf = b.const_f32(-1e38_f32);

    let half_dim = b.ushr(head_dim, c1);
    let h_group_start = b.umul(kv_h, c6);
    let qh = b.umul(qi, num_heads);
    let group_row_base = b.uadd(qh, h_group_start);

    let q_regs = [0_u32, 1, 2, 3, 4, 5].map(|g| {
        let g_c = b.const_u32(g);
        let row_head = b.uadd(group_row_base, g_c);
        let q_base = b.umul(row_head, head_dim);
        let mut regs = [f_zero; 4];
        for p in 0_u32..2 {
            let word_off = if p == 0 { lid } else { b.uadd(lid, c64) };
            let r0 = b.local_f32_var();
            let r1 = b.local_f32_var();
            b.store_var(r0, f_zero);
            b.store_var(r1, f_zero);
            let in_dim = b.u_lt(word_off, half_dim);
            b.emit_if(in_dim, |b| {
                let d0 = b.ushl(word_off, c1);
                let d1 = b.uadd(d0, c1);
                let i0 = b.uadd(q_base, d0);
                let i1 = b.uadd(q_base, d1);
                let q0 = b.load_sb_f32(q_buf, i0);
                let q1 = b.load_sb_f32(q_buf, i1);
                b.store_var(r0, q0);
                b.store_var(r1, q1);
            });
            let idx = usize::try_from(p * 2).unwrap_or(0);
            regs[idx] = b.load_var_f32(r0);
            regs[idx + 1] = b.load_var_f32(r1);
        }
        regs
    });

    let o_vars = [0_u8; 6].map(|_| [0_u8; 4].map(|_| b.local_f32_var()));
    let m_vars = [0_u8; 6].map(|_| b.local_f32_var());
    let l_vars = [0_u8; 6].map(|_| b.local_f32_var());
    let score_vars = [0_u8; 6].map(|_| b.local_f32_var());
    for g in 0_usize..6 {
        for &ov in &o_vars[g] {
            b.store_var(ov, f_zero);
        }
        b.store_var(m_vars[g], f_neg_inf);
        b.store_var(l_vars[g], f_zero);
        b.store_var(score_vars[g], f_neg_inf);
    }

    let kv_stride_elems = b.umul(num_kv_heads, head_dim);
    let kv_word_stride = b.ushr(kv_stride_elems, c1);
    let kv_head_elems = b.umul(kv_h, head_dim);
    let kv_head_word_off = b.ushr(kv_head_elems, c1);

    FlashGqa6Context {
        k_buf,
        v_buf,
        smem_probs,
        wg_reduce,
        lid,
        half_dim,
        kv_word_stride,
        kv_head_word_off,
        scale,
        q_regs,
        o_vars,
        m_vars,
        l_vars,
        score_vars,
    }
}

/// Emits coalesced GQA-6 FlashAttention-2 prefill (`BK = 64`, arbitrary `total_seq`, packed FP16 KV).
///
/// Supports even `head_dim <= 256` with coalesced unit-stride `K`/`V` loads (`1,536` bytes shared
/// probs + optional `1,536` bytes fallback reduction), eliminating the `total_seq <= 512` cliff
/// and 2 KiB strided K loads.
///
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`u32`), `2` read-only `V` (`u32`),
/// `3` writable `out` (`f32`). Push constants (`8 × u32`): `[query_len, total_seq, past_len,
/// num_heads, num_kv_heads, head_dim, scale_bits, causal]`.
/// Dispatch: `(1, num_kv_heads, query_len)` with `num_heads == num_kv_heads * 6`.
/// Push constants (`9 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads,
/// head_dim, scale_bits, causal, use_decode_params]`.
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`u32`), `2` read-only `V` (`u32`),
/// `3` writable `O` (`f32`), `4` read-only `decode_params` (`u32[4]`).
#[must_use]
pub fn attn_flash_gqa6_prefill_f16kv_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 9);
    let push_var = push_var.unwrap_or(0);
    let q_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let k_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let v_buf = b.storage_buffer(2, ElemType::U32, AccessMode::ReadOnly);
    let o_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);
    let params_buf = b.storage_buffer(4, ElemType::U32, AccessMode::ReadOnly);

    let smem_probs = b.workgroup_f32_array(ATTN_FUSED_GQA6_RATIO * WORKGROUP_X);
    let wg_reduce =
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(ATTN_FUSED_GQA6_RATIO * WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let kv_h = b.load_input_component(wid_vec, 1);
    let qi = b.load_input_component(wid_vec, 2);

    let push_total_seq = b.load_push(push_var, 1);
    let push_past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let scale_bits = b.load_push(push_var, 6);
    let causal = b.load_push(push_var, 7);
    let use_decode_params = b.load_push(push_var, 8);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let use_dp = b.u_ne(use_decode_params, c0);
    let dp_total_seq = b.load_sb_u32(params_buf, c1);
    let dp_past_len = b.load_sb_u32(params_buf, c2);
    let total_seq = b.select(b.u32_t, use_dp, dp_total_seq, push_total_seq);
    let past_len = b.select(b.u32_t, use_dp, dp_past_len, push_past_len);

    let valid_len = attn_valid_len(&mut b, qi, past_len, total_seq, causal);
    let ctx = build_flash_gqa6_context(
        &mut b,
        q_buf,
        k_buf,
        v_buf,
        smem_probs,
        wg_reduce,
        lid,
        kv_h,
        qi,
        num_heads,
        num_kv_heads,
        head_dim,
        scale,
    );

    let c6 = b.const_u32(ATTN_FUSED_GQA6_RATIO);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);

    let has_tokens = b.u_lt(c0, valid_len);
    b.emit_if(has_tokens, |b| {
        emit_flash_gqa6_tile_range(b, &ctx, c0, valid_len);
    });

    let h_group_start = b.umul(kv_h, c6);
    let qh = b.umul(qi, num_heads);
    let group_row_base = b.uadd(qh, h_group_start);
    for g in 0_usize..6 {
        let g_c = b.const_u32(u32::try_from(g).unwrap_or(0));
        let row_head = b.uadd(group_row_base, g_c);
        let o_base = b.umul(row_head, head_dim);
        let l_val = b.load_var_f32(ctx.l_vars[g]);
        let l_pos = b.f_gt(l_val, f_zero);
        let inv_raw = b.fdiv(f_one, l_val);
        let inv_l = b.select(b.f32_t, l_pos, inv_raw, f_zero);
        for p in 0_u32..2 {
            let word_off = if p == 0 { lid } else { b.uadd(lid, c64) };
            let in_dim = b.u_lt(word_off, ctx.half_dim);
            b.emit_if(in_dim, |b| {
                let d0 = b.ushl(word_off, c1);
                let d1 = b.uadd(d0, c1);
                let base_idx = usize::try_from(p * 2).unwrap_or(0);
                let o0 = b.load_var_f32(ctx.o_vars[g][base_idx]);
                let o1 = b.load_var_f32(ctx.o_vars[g][base_idx + 1]);
                let v0 = b.fmul_nc(o0, inv_l);
                let v1 = b.fmul_nc(o1, inv_l);
                let i0 = b.uadd(o_base, d0);
                let i1 = b.uadd(o_base, d1);
                b.store_sb_f32(o_buf, i0, v0);
                b.store_sb_f32(o_buf, i1, v1);
            });
        }
    }

    b.finish()
}

struct FlashGqa6Bq4Context {
    k_buf: u32,
    v_buf: u32,
    smem_kv: u32,
    smem_probs: Option<u32>,
    wg_reduce: Option<u32>,
    lid_x: u32,
    tid: u32,
    my_vec_idx: u32,
    my_is_hi: u32,
    my_valid_len: u32,
    tile_valid_len: u32,
    vec_dim: u32,
    kv_vec_stride: u32,
    kv_head_vec_off: u32,
    scale: u32,
    reduce_bases: [u32; 3],
    prob_bases: [u32; 3],
    q_regs: [[u32; 4]; 3],
    o_vars: [[u32; 4]; 3],
    m_vars: [u32; 3],
    l_vars: [u32; 3],
    score_vars: [u32; 3],
}

fn emit_flash_gqa6_bq4_stage_kv_tile(
    b: &mut ShaderBuilder,
    buf: u32,
    ctx: &FlashGqa6Bq4Context,
    k_start: u32,
) {
    let c0 = b.const_u32(0);
    let c5 = b.const_u32(5);
    let c31 = b.const_u32(31);
    let c256 = b.const_u32(256);
    let uvec4_zero = b.composite_construct(b.uvec4_t, &[c0, c0, c0, c0]);

    for pass in 0_u32..2 {
        let slot = if pass == 0 {
            ctx.tid
        } else {
            b.uadd(ctx.tid, c256)
        };
        let t_local = b.ushr(slot, c5);
        let v = b.uand(slot, c31);
        let t_abs = b.uadd(k_start, t_local);
        let t_ok = b.u_lt(t_abs, ctx.tile_valid_len);
        let v_ok = b.u_lt(v, ctx.vec_dim);
        let in_bounds = b.logical_and(t_ok, v_ok);

        let uv_var = b.local_uvec4_var();
        b.store_var(uv_var, uvec4_zero);
        b.emit_if(in_bounds, |b| {
            let t_off = b.umul(t_abs, ctx.kv_vec_stride);
            let h_off = b.uadd(t_off, ctx.kv_head_vec_off);
            let idx = b.uadd(h_off, v);
            let loaded = b.load_sb_uvec4(buf, idx);
            b.store_var(uv_var, loaded);
        });
        let uv = b.load_var_uvec4(uv_var);
        b.store_wg_uvec4(ctx.smem_kv, slot, uv);
    }
}

fn emit_flash_gqa6_bq4_unpack_4elems(
    b: &mut ShaderBuilder,
    smem_kv: u32,
    slot: u32,
    is_hi: u32,
) -> [u32; 4] {
    let uv = b.load_wg_uvec4(smem_kv, slot);
    let c_0 = b.composite_extract(b.u32_t, uv, 0);
    let c_1 = b.composite_extract(b.u32_t, uv, 1);
    let c_2 = b.composite_extract(b.u32_t, uv, 2);
    let c_3 = b.composite_extract(b.u32_t, uv, 3);
    let w0 = b.select(b.u32_t, is_hi, c_2, c_0);
    let w1 = b.select(b.u32_t, is_hi, c_3, c_1);
    let (e0, e1) = b.unpack_half_pair(w0);
    let (e2, e3) = b.unpack_half_pair(w1);
    [e0, e1, e2, e3]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits BQ=4 BK=16 GQA-3/wave tiled QK^T, scalarized online softmax, and PV accumulation with shared K/V staging."
)]
fn emit_flash_gqa6_bq4_tile_loop(b: &mut ShaderBuilder, ctx: &FlashGqa6Bq4Context) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c5 = b.const_u32(5);
    let c16 = b.const_u32(ATTN_FLASH_GQA6_BQ4_BK);
    let f_zero = b.const_f32(0.0);
    let f_neg_inf = b.const_f32(-1e38_f32);
    let in_bk = b.u_lt(ctx.lid_x, c16);
    let clamped_lid_x = b.select(b.u32_t, in_bk, ctx.lid_x, c0);

    b.emit_for_range(c0, ctx.tile_valid_len, c16, |b, k_start| {
        let is_first_tile = b.u_eq(k_start, c0);
        emit_flash_gqa6_bq4_stage_kv_tile(b, ctx.k_buf, ctx, k_start);
        b.workgroup_barrier();

        for &sv in &ctx.score_vars {
            b.store_var(sv, f_neg_inf);
        }

        // Phase 1: QK^T over BK=16 cached K tokens (zero inner-loop bounds branches).
        b.emit_for_range(c0, c16, c1, |b, tk| {
            let tk_row = b.ushl(tk, c5);
            let kv_slot = b.uadd(tk_row, ctx.my_vec_idx);
            let k_vals = emit_flash_gqa6_bq4_unpack_4elems(b, ctx.smem_kv, kv_slot, ctx.my_is_hi);
            let partials = ctx.q_regs.map(|qr| {
                let p0 = b.fmul_nc(qr[0], k_vals[0]);
                let p1 = b.fmul_nc(qr[1], k_vals[1]);
                let p2 = b.fmul_nc(qr[2], k_vals[2]);
                let p3 = b.fmul_nc(qr[3], k_vals[3]);
                let s01 = b.fadd_nc(p0, p1);
                let s23 = b.fadd_nc(p2, p3);
                b.fadd_nc(s01, s23)
            });
            let dots = emit_gqa_reduce_n_vals(
                b,
                ctx.wg_reduce,
                &ctx.reduce_bases,
                ctx.lid_x,
                partials,
                false,
            );
            if let Some(smem_p) = ctx.smem_probs {
                let is_t0 = b.u_eq(ctx.lid_x, c0);
                b.emit_if(is_t0, |b| {
                    for (&dot, &p_base) in dots.iter().zip(&ctx.prob_bases) {
                        let scaled = b.fmul_nc(dot, ctx.scale);
                        let dst = b.uadd(p_base, tk);
                        b.store_wg_f32(smem_p, dst, scaled);
                    }
                });
            } else {
                let is_my_tk = b.u_eq(ctx.lid_x, tk);
                b.emit_if(is_my_tk, |b| {
                    for (&dot, &sv) in dots.iter().zip(&ctx.score_vars) {
                        let scaled = b.fmul_nc(dot, ctx.scale);
                        b.store_var(sv, scaled);
                    }
                });
            }
        });

        // Wait until all waves finish reading K from smem_kv before staging V into smem_kv.
        b.workgroup_barrier();
        emit_flash_gqa6_bq4_stage_kv_tile(b, ctx.v_buf, ctx, k_start);

        // Phase 2: Scalarized Online Softmax across the 16-token tile per query head.
        let k_abs = b.uadd(k_start, ctx.lid_x);
        let k_valid = b.u_lt(k_abs, ctx.my_valid_len);
        let active_tk = b.logical_and(in_bk, k_valid);
        for g in 0_usize..3 {
            let raw_score = if let Some(smem_p) = ctx.smem_probs {
                let p_idx = b.uadd(ctx.prob_bases[g], clamped_lid_x);
                let loaded = b.load_wg_f32(smem_p, p_idx);
                b.select(b.f32_t, active_tk, loaded, f_neg_inf)
            } else {
                let s = b.load_var_f32(ctx.score_vars[g]);
                b.select(b.f32_t, active_tk, s, f_neg_inf)
            };

            let tile_max = emit_gqa_reduce_n_vals(
                b,
                ctx.wg_reduce,
                &[ctx.reduce_bases[g]],
                ctx.lid_x,
                [raw_score],
                true,
            )[0];

            let m_old = b.load_var_f32(ctx.m_vars[g]);
            let max_cand = b.f_max(m_old, tile_max);
            let m_new = b.select(b.f32_t, is_first_tile, tile_max, max_cand);
            let diff_m = b.fsub_nc(m_old, m_new);
            let alpha_raw = b.f_exp(diff_m);
            let alpha = b.select(b.f32_t, is_first_tile, f_zero, alpha_raw);
            b.store_var(ctx.m_vars[g], m_new);

            let shifted = b.fsub_nc(raw_score, m_new);
            let e_raw = b.f_exp(shifted);
            let e = b.select(b.f32_t, active_tk, e_raw, f_zero);
            if let Some(smem_p) = ctx.smem_probs {
                b.emit_if(in_bk, |b| {
                    let dst = b.uadd(ctx.prob_bases[g], ctx.lid_x);
                    b.store_wg_f32(smem_p, dst, e);
                });
            } else {
                b.store_var(ctx.score_vars[g], e);
            }

            let tile_sum = emit_gqa_reduce_n_vals(
                b,
                ctx.wg_reduce,
                &[ctx.reduce_bases[g]],
                ctx.lid_x,
                [e],
                false,
            )[0];
            let l_old = b.load_var_f32(ctx.l_vars[g]);
            let l_scaled = b.fmul_nc(l_old, alpha);
            let l_new = b.fadd_nc(l_scaled, tile_sum);
            b.store_var(ctx.l_vars[g], l_new);
            for &ov in &ctx.o_vars[g] {
                let cur_o = b.load_var_f32(ov);
                let rescaled = b.fmul_nc(cur_o, alpha);
                b.store_var(ov, rescaled);
            }
        }
        // Wait until staged V in smem_kv (and smem_probs when used) are visible.
        b.workgroup_barrier();

        // Phase 3: PV accumulation over BK=16 cached V tokens (zero inner-loop bounds branches).
        b.emit_for_range(c0, c16, c1, |b, tk| {
            let tk_row = b.ushl(tk, c5);
            let kv_slot = b.uadd(tk_row, ctx.my_vec_idx);
            let v_vals = emit_flash_gqa6_bq4_unpack_4elems(b, ctx.smem_kv, kv_slot, ctx.my_is_hi);
            for g in 0_usize..3 {
                let p = if let Some(smem_p) = ctx.smem_probs {
                    let p_idx = b.uadd(ctx.prob_bases[g], tk);
                    b.load_wg_f32(smem_p, p_idx)
                } else {
                    let prob_lane = b.load_var_f32(ctx.score_vars[g]);
                    b.subgroup_shuffle(b.f32_t, prob_lane, tk)
                };
                for (&ov, &vv) in ctx.o_vars[g].iter().zip(&v_vals) {
                    let prod = b.fmul_nc(p, vv);
                    let prev = b.load_var_f32(ov);
                    let next = b.fadd_nc(prev, prod);
                    b.store_var(ov, next);
                }
            }
        });

        let next_start = b.uadd(k_start, c16);
        let has_more = b.u_lt(next_start, ctx.tile_valid_len);
        b.emit_if(has_more, |b| {
            b.workgroup_barrier();
        });
    });
}

/// Emits multi-query (`BQ = 4`, `BK = 16`, GQA-3/wave) `FlashAttention-2` prefill SPIR-V 1.6 words.
///
/// Cooperatively stages `16` FP16 `K`/`V` tokens per tile into `8 KiB` shared `uvec4` memory via
/// `2x load_sb_uvec4` per thread (`local_size = [64, 4, 1]`, total LDS `8_192` bytes with subgroup
/// shuffle, splitting the 6 GQA query heads across `wid.x in 0..2`). Requires `head_dim <= 256` and `head_dim % 8 == 0`.
///
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`uvec4`), `2` read-only `V` (`uvec4`),
/// `3` writable `O` (`f32`), `4` read-only `decode_params` (`u32[4]`).
/// Push constants (`9 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads,
/// head_dim, scale_bits, causal, use_decode_params]`.
/// Dispatch: `(2, num_kv_heads, query_len.div_ceil(4))`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Builds BQ=4 GQA-3/wave multi-query FlashAttention prefill shader with cooperative KV staging."
)]
pub fn attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 9);
    let push_var = push_var.unwrap_or(0);
    let q_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let k_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let v_buf = b.storage_buffer(2, ElemType::Uvec4, AccessMode::ReadOnly);
    let o_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);
    let params_buf = b.storage_buffer(4, ElemType::U32, AccessMode::ReadOnly);

    let smem_kv = b.workgroup_uvec4_array(ATTN_FLASH_GQA6_BQ4_SMEM_KV_UVEC4S);
    let smem_probs =
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(ATTN_FLASH_GQA6_BQ4_SMEM_PROBS_F32S));
    let wg_reduce = (!use_subgroup_shuffle).then(|| {
        b.workgroup_f32_array(
            ATTN_FLASH_GQA6_BQ4_Q_TILE * ATTN_FLASH_GQA6_BQ4_HEADS_PER_WG * WORKGROUP_X,
        )
    });

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid_x = b.load_input_component(lid_vec, 0);
    let lid_y = b.load_input_component(lid_vec, 1);
    let head_half = b.load_input_component(wid_vec, 0);
    let kv_h = b.load_input_component(wid_vec, 1);
    let q_tile = b.load_input_component(wid_vec, 2);

    let query_len = b.load_push(push_var, 0);
    let push_total_seq = b.load_push(push_var, 1);
    let push_past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let scale_bits = b.load_push(push_var, 6);
    let causal = b.load_push(push_var, 7);
    let use_decode_params = b.load_push(push_var, 8);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c6 = b.const_u32(ATTN_FUSED_GQA6_RATIO);
    let c64 = b.const_u32(WORKGROUP_X);
    let c_prob_q_stride = b.const_u32(ATTN_FLASH_GQA6_BQ4_HEADS_PER_WG * ATTN_FLASH_GQA6_BQ4_BK);
    let c_red_q_stride = b.const_u32(ATTN_FLASH_GQA6_BQ4_HEADS_PER_WG * WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let f_neg_inf = b.const_f32(-1e38_f32);

    let use_dp = b.u_ne(use_decode_params, c0);
    let dp_total_seq = b.load_sb_u32(params_buf, c1);
    let dp_past_len = b.load_sb_u32(params_buf, c2);
    let total_seq = b.select(b.u32_t, use_dp, dp_total_seq, push_total_seq);
    let past_len = b.select(b.u32_t, use_dp, dp_past_len, push_past_len);

    let tid_y = b.umul(lid_y, c64);
    let tid = b.uadd(tid_y, lid_x);

    let qi_base = b.ushl(q_tile, c2);
    let qi = b.uadd(qi_base, lid_y);
    let qi_ok = b.u_lt(qi, query_len);
    let my_valid_raw = attn_valid_len(&mut b, qi, past_len, total_seq, causal);
    let my_valid_len = b.select(b.u32_t, qi_ok, my_valid_raw, c0);

    let has_q_len = b.u_lt(c0, query_len);
    let qm1_raw = b.usub(query_len, c1);
    let qm1 = b.select(b.u32_t, has_q_len, qm1_raw, c0);
    let q_tile_end = b.uadd(qi_base, c3);
    let end_lt = b.u_lt(q_tile_end, qm1);
    let q_tile_last = b.select(b.u32_t, end_lt, q_tile_end, qm1);
    let tile_valid_raw = attn_valid_len(&mut b, q_tile_last, past_len, total_seq, causal);
    let tile_active = b.u_lt(qi_base, query_len);
    let tile_valid_len = b.select(b.u32_t, tile_active, tile_valid_raw, c0);

    let vec_dim = b.ushr(head_dim, c3);
    let kv_stride_elems = b.umul(num_kv_heads, head_dim);
    let kv_vec_stride = b.ushr(kv_stride_elems, c3);
    let kv_head_elems = b.umul(kv_h, head_dim);
    let kv_head_vec_off = b.ushr(kv_head_elems, c3);

    let my_vec_idx = b.ushr(lid_x, c1);
    let my_in_dim = b.u_lt(my_vec_idx, vec_dim);
    let lane_bit = b.uand(lid_x, c1);
    let my_is_hi = b.u_ne(lane_bit, c0);
    let my_d0 = b.ushl(lid_x, c2);
    let load_q_ok = b.logical_and(qi_ok, my_in_dim);

    let g_offset = b.umul(head_half, c3);
    let kv_group_start = b.umul(kv_h, c6);
    let h_group_start = b.uadd(kv_group_start, g_offset);
    let qh = b.umul(qi, num_heads);
    let group_row_base = b.uadd(qh, h_group_start);
    let q_regs = [0_u32, 1, 2].map(|g| {
        let g_c = b.const_u32(g);
        let row_head = b.uadd(group_row_base, g_c);
        let head_q_off = b.umul(row_head, head_dim);
        let q_elem_base = b.uadd(head_q_off, my_d0);
        let r_vars = [0_u8; 4].map(|_| b.local_f32_var());
        for &rv in &r_vars {
            b.store_var(rv, f_zero);
        }
        b.emit_if(load_q_ok, |b| {
            for (comp, &rv) in r_vars.iter().enumerate() {
                let comp_c = b.const_u32(u32::try_from(comp).unwrap_or(0));
                let idx = b.uadd(q_elem_base, comp_c);
                let qv = b.load_sb_f32(q_buf, idx);
                b.store_var(rv, qv);
            }
        });
        r_vars.map(|rv| b.load_var_f32(rv))
    });

    let o_vars = [0_u8; 3].map(|_| [0_u8; 4].map(|_| b.local_f32_var()));
    let m_vars = [0_u8; 3].map(|_| b.local_f32_var());
    let l_vars = [0_u8; 3].map(|_| b.local_f32_var());
    let score_vars = [0_u8; 3].map(|_| b.local_f32_var());
    for g in 0_usize..3 {
        for &ov in &o_vars[g] {
            b.store_var(ov, f_zero);
        }
        b.store_var(m_vars[g], f_neg_inf);
        b.store_var(l_vars[g], f_zero);
        b.store_var(score_vars[g], f_neg_inf);
    }

    let prob_q_off = b.umul(lid_y, c_prob_q_stride);
    let red_q_off = b.umul(lid_y, c_red_q_stride);
    let prob_bases = [0_u32, 1, 2].map(|g| {
        let g_off = b.const_u32(g * ATTN_FLASH_GQA6_BQ4_BK);
        b.uadd(prob_q_off, g_off)
    });
    let reduce_bases = [0_u32, 1, 2].map(|g| {
        let g_off = b.const_u32(g * WORKGROUP_X);
        b.uadd(red_q_off, g_off)
    });

    let ctx = FlashGqa6Bq4Context {
        k_buf,
        v_buf,
        smem_kv,
        smem_probs,
        wg_reduce,
        lid_x,
        tid,
        my_vec_idx,
        my_is_hi,
        my_valid_len,
        tile_valid_len,
        vec_dim,
        kv_vec_stride,
        kv_head_vec_off,
        scale,
        reduce_bases,
        prob_bases,
        q_regs,
        o_vars,
        m_vars,
        l_vars,
        score_vars,
    };

    let has_tokens = b.u_lt(c0, tile_valid_len);
    b.emit_if(has_tokens, |b| {
        emit_flash_gqa6_bq4_tile_loop(b, &ctx);
    });

    b.emit_if(load_q_ok, |b| {
        for g in 0_usize..3 {
            let g_c = b.const_u32(u32::try_from(g).unwrap_or(0));
            let row_head = b.uadd(group_row_base, g_c);
            let o_base = b.umul(row_head, head_dim);
            let o_elem_base = b.uadd(o_base, my_d0);
            let l_val = b.load_var_f32(ctx.l_vars[g]);
            let l_pos = b.f_gt(l_val, f_zero);
            let inv_raw = b.fdiv(f_one, l_val);
            let inv_l = b.select(b.f32_t, l_pos, inv_raw, f_zero);
            for (comp, &ov) in ctx.o_vars[g].iter().enumerate() {
                let comp_c = b.const_u32(u32::try_from(comp).unwrap_or(0));
                let ov_val = b.load_var_f32(ov);
                let out_val = b.fmul_nc(ov_val, inv_l);
                let idx = b.uadd(o_elem_base, comp_c);
                b.store_sb_f32(o_buf, idx, out_val);
            }
        }
    });

    b.finish_with_local_size([WORKGROUP_X, ATTN_FLASH_GQA6_BQ4_Q_TILE, 1])
}

/// Emits Split-K GQA-6 `FlashDecoding` partial kernel (`BK = 64`, packed FP16 KV).
///
/// Each workgroup `(split_id, kv_h, 0)` processes `[split_start..split_end]` of the KV cache across
/// all 6 GQA query heads coalesced and writes unnormalized `(o_acc[head_dim], m, l)` per head
/// into `partial_buf`.
///
/// Bindings: `0` read-only `Q` (`f32`), `1` read-only `K` (`u32`), `2` read-only `V` (`u32`),
/// `3` writable `partial_out` (`f32`, `[num_splits, num_heads, head_dim + 2]`),
/// `4` read-only `decode_params` (`u32[4]`).
/// Push constants (`10 × u32`): `[query_len(=1), total_seq, past_len, num_heads, num_kv_heads,
/// head_dim, scale_bits, causal, num_splits, use_decode_params]`.
/// Dispatch: `(num_splits, num_kv_heads, 1)`.
#[must_use]
pub fn attn_flash_gqa6_decode_splitk_f16kv_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    emit_attn_flash_gqa6_decode_splitk(use_subgroup_shuffle, false, false)
}

/// Emits Split-K GQA-3/wave `FlashDecoding` partial kernel with `uvec4` Q/K/V loads (`head_dim % 8 == 0`).
///
/// Splits the 6 GQA heads across `wid.z in 0..2` (`3` GQA heads per wave64) to halve live
/// register pressure while using `128-bit` `vec4`/`uvec4` loads. Requires `head_dim <= 256` and
/// `head_dim % 8 == 0`.
/// Dispatch: `(num_splits, num_kv_heads, 2)`.
#[must_use]
pub fn attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_attn_flash_gqa6_decode_splitk(use_subgroup_shuffle, true, false)
}

/// Emits single-split direct-write GQA-3/wave `FlashDecoding` decode kernel with `uvec4` Q/K/V/O (`head_dim % 8 == 0`).
///
/// Writes final normalized `o_acc / l` directly as `vec4` into `out_buf` (`[num_heads, head_dim]`)
/// without `partial_buf` staging or a separate combine pass (`num_splits == 1`, `total_seq < 64`).
/// Dispatch: `(1, num_kv_heads, 2)`.
#[must_use]
pub fn attn_flash_gqa6_decode_uvec4_f16kv_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    emit_attn_flash_gqa6_decode_splitk(use_subgroup_shuffle, true, true)
}

#[expect(
    clippy::too_many_lines,
    reason = "Shares u32 GQA-6 and GQA-3/wave uvec4 Split-K/direct-write FlashDecoding emission cleanly."
)]
fn emit_attn_flash_gqa6_decode_splitk(
    use_subgroup_shuffle: bool,
    use_uvec4_kv: bool,
    direct_output: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 10);
    let push_var = push_var.unwrap_or(0);
    let q_ty = if use_uvec4_kv {
        ElemType::Vec4
    } else {
        ElemType::F32
    };
    let q_buf = b.storage_buffer(0, q_ty, AccessMode::ReadOnly);
    let kv_ty = if use_uvec4_kv {
        ElemType::Uvec4
    } else {
        ElemType::U32
    };
    let k_buf = b.storage_buffer(1, kv_ty, AccessMode::ReadOnly);
    let v_buf = b.storage_buffer(2, kv_ty, AccessMode::ReadOnly);
    let out_ty = if use_uvec4_kv && direct_output {
        ElemType::Vec4
    } else {
        ElemType::F32
    };
    let partial_buf = b.storage_buffer(3, out_ty, AccessMode::ReadWrite);
    let params_buf = b.storage_buffer(4, ElemType::U32, AccessMode::ReadOnly);

    let gqa_heads_per_wg = if use_uvec4_kv {
        3
    } else {
        ATTN_FUSED_GQA6_RATIO
    };
    let smem_probs = (!use_uvec4_kv || !use_subgroup_shuffle)
        .then(|| b.workgroup_f32_array(gqa_heads_per_wg * WORKGROUP_X));
    let wg_reduce =
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(gqa_heads_per_wg * WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let split_id = b.load_input_component(wid_vec, 0);
    let kv_h = b.load_input_component(wid_vec, 1);
    let z_group = b.load_input_component(wid_vec, 2);

    let push_total_seq = b.load_push(push_var, 1);
    let push_past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let scale_bits = b.load_push(push_var, 6);
    let causal = b.load_push(push_var, 7);
    let push_num_splits = b.load_push(push_var, 8);
    let use_decode_params = b.load_push(push_var, 9);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c6 = b.const_u32(ATTN_FUSED_GQA6_RATIO);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_neg_inf = b.const_f32(-1e38_f32);
    let use_dp = b.u_ne(use_decode_params, c0);
    let dp_total_seq = b.load_sb_u32(params_buf, c1);
    let dp_past_len = b.load_sb_u32(params_buf, c2);
    let dp_num_splits = b.load_sb_u32(params_buf, c3);
    let total_seq = b.select(b.u32_t, use_dp, dp_total_seq, push_total_seq);
    let past_len = b.select(b.u32_t, use_dp, dp_past_len, push_past_len);
    let num_splits = b.select(b.u32_t, use_dp, dp_num_splits, push_num_splits);
    let valid_len = attn_valid_len(&mut b, c0, past_len, total_seq, causal);

    let splits_m1 = b.usub(num_splits, c1);
    let num = b.uadd(valid_len, splits_m1);
    let chunk = b.udiv(num, num_splits);
    let split_start = b.umul(split_id, chunk);
    let split_end_raw = b.uadd(split_start, chunk);
    let end_lt = b.u_lt(split_end_raw, valid_len);
    let split_end = b.select(b.u32_t, end_lt, split_end_raw, valid_len);
    let has_work = b.u_lt(split_start, split_end);

    let slot_stride = b.uadd(head_dim, c2);
    let split_head_base = b.umul(split_id, num_heads);
    let h_group_start = b.umul(kv_h, c6);

    if !use_uvec4_kv {
        let ctx = build_flash_gqa6_context(
            &mut b,
            q_buf,
            k_buf,
            v_buf,
            smem_probs.unwrap_or(0),
            wg_reduce,
            lid,
            kv_h,
            c0,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        );
        b.emit_if(has_work, |b| {
            emit_flash_gqa6_tile_range(b, &ctx, split_start, split_end);
        });
        for g in 0_usize..6 {
            let g_c = b.const_u32(u32::try_from(g).unwrap_or(0));
            let head = b.uadd(h_group_start, g_c);
            let slot_idx = b.uadd(split_head_base, head);
            let slot_base = b.umul(slot_idx, slot_stride);

            for p in 0_u32..2 {
                let word_off = if p == 0 { lid } else { b.uadd(lid, c64) };
                let in_dim = b.u_lt(word_off, ctx.half_dim);
                b.emit_if(in_dim, |b| {
                    let d0 = b.ushl(word_off, c1);
                    let d1 = b.uadd(d0, c1);
                    let base_idx = usize::try_from(p * 2).unwrap_or(0);
                    let v0 = b.load_var_f32(ctx.o_vars[g][base_idx]);
                    let v1 = b.load_var_f32(ctx.o_vars[g][base_idx + 1]);
                    let i0 = b.uadd(slot_base, d0);
                    let i1 = b.uadd(slot_base, d1);
                    b.store_sb_f32(partial_buf, i0, v0);
                    b.store_sb_f32(partial_buf, i1, v1);
                });
            }
            let is_t0 = b.u_eq(lid, c0);
            b.emit_if(is_t0, |b| {
                let m_idx = b.uadd(slot_base, head_dim);
                let l_idx = b.uadd(m_idx, c1);
                let m_val = b.load_var_f32(ctx.m_vars[g]);
                let l_val = b.load_var_f32(ctx.l_vars[g]);
                b.store_sb_f32(partial_buf, m_idx, m_val);
                b.store_sb_f32(partial_buf, l_idx, l_val);
            });
        }
        return b.finish();
    }

    let z_ok = b.u_lt(z_group, c2);
    b.emit_if(z_ok, |b| {
        let z_head_off = b.umul(z_group, c3);
        let h_sub_start = b.uadd(h_group_start, z_head_off);

        let vec_dim = b.ushr(head_dim, c3);
        let q_vec_stride = b.ushr(head_dim, c2);
        let kv_stride_elems = b.umul(num_kv_heads, head_dim);
        let kv_vec_stride = b.ushr(kv_stride_elems, c3);
        let kv_head_elems = b.umul(kv_h, head_dim);
        let kv_head_vec_off = b.ushr(kv_head_elems, c3);
        let my_vec_idx = b.ushr(lid, c1);
        let my_in_dim = b.u_lt(my_vec_idx, vec_dim);
        let lane_bit = b.uand(lid, c1);
        let my_is_hi = b.u_ne(lane_bit, c0);
        let my_d0 = b.ushl(lid, c2);

        let vec_zero = b.composite_construct(b.vec4f32_t, &[f_zero, f_zero, f_zero, f_zero]);
        let q_regs = [0_u32, 1, 2].map(|g| {
            let g_c = b.const_u32(g);
            let row_head = b.uadd(h_sub_start, g_c);
            let q_vec_base = b.umul(row_head, q_vec_stride);
            let q_vec_idx = b.uadd(q_vec_base, lid);
            let q_var = b.local_vec4_var();
            b.store_var(q_var, vec_zero);
            b.emit_if(my_in_dim, |b| {
                let qv = b.load_sb_vec4(q_buf, q_vec_idx);
                b.store_var(q_var, qv);
            });
            let loaded = b.load_var_vec4(q_var);
            [0_u32, 1, 2, 3].map(|comp| b.composite_extract(b.f32_t, loaded, comp))
        });

        let o_vars = [0_u8; 3].map(|_| [0_u8; 4].map(|_| b.local_f32_var()));
        let m_vars = [0_u8; 3].map(|_| b.local_f32_var());
        let l_vars = [0_u8; 3].map(|_| b.local_f32_var());
        let score_vars = [0_u8; 3].map(|_| b.local_f32_var());
        for g in 0_usize..3 {
            for &ov in &o_vars[g] {
                b.store_var(ov, f_zero);
            }
            b.store_var(m_vars[g], f_neg_inf);
            b.store_var(l_vars[g], f_zero);
            b.store_var(score_vars[g], f_neg_inf);
        }

        let reduce_bases = [0_u32, 1, 2].map(|g| b.const_u32(g * WORKGROUP_X));
        let score_bases = [0_u32, 1, 2].map(|g| b.const_u32(g * WORKGROUP_X));

        b.emit_if(has_work, |b| {
            let load_kv_uvec4 = |b: &mut ShaderBuilder, buf: u32, vec_base: u32| -> [u32; 4] {
                let e_vars = [0_u8; 4].map(|_| b.local_f32_var());
                for &ev in &e_vars {
                    b.store_var(ev, f_zero);
                }
                b.emit_if(my_in_dim, |b| {
                    let idx = b.uadd(vec_base, my_vec_idx);
                    let uv = b.load_sb_uvec4(buf, idx);
                    let c_0 = b.composite_extract(b.u32_t, uv, 0);
                    let c_1 = b.composite_extract(b.u32_t, uv, 1);
                    let c_2 = b.composite_extract(b.u32_t, uv, 2);
                    let c_3 = b.composite_extract(b.u32_t, uv, 3);
                    let w0 = b.select(b.u32_t, my_is_hi, c_2, c_0);
                    let w1 = b.select(b.u32_t, my_is_hi, c_3, c_1);
                    let (e0, e1) = b.unpack_half_pair(w0);
                    let (e2, e3) = b.unpack_half_pair(w1);
                    b.store_var(e_vars[0], e0);
                    b.store_var(e_vars[1], e1);
                    b.store_var(e_vars[2], e2);
                    b.store_var(e_vars[3], e3);
                });
                e_vars.map(|ev| b.load_var_f32(ev))
            };

            b.emit_for_range(split_start, split_end, c64, |b, k_start| {
                let rem = b.usub(split_end, k_start);
                let rem_lt64 = b.u_lt(rem, c64);
                let tile_len = b.select(b.u32_t, rem_lt64, rem, c64);
                let is_first_tile = b.u_eq(k_start, split_start);

                for &sv in &score_vars {
                    b.store_var(sv, f_neg_inf);
                }

                b.emit_for_range(c0, tile_len, c1, |b, tk| {
                    let k_idx = b.uadd(k_start, tk);
                    let k_off = b.umul(k_idx, kv_vec_stride);
                    let k_vec_base = b.uadd(k_off, kv_head_vec_off);
                    let k_vals = load_kv_uvec4(b, k_buf, k_vec_base);
                    let partials = q_regs.map(|qr| {
                        let p0 = b.fmul_nc(qr[0], k_vals[0]);
                        let p1 = b.fmul_nc(qr[1], k_vals[1]);
                        let p2 = b.fmul_nc(qr[2], k_vals[2]);
                        let p3 = b.fmul_nc(qr[3], k_vals[3]);
                        let s01 = b.fadd_nc(p0, p1);
                        let s23 = b.fadd_nc(p2, p3);
                        b.fadd_nc(s01, s23)
                    });
                    let dots =
                        emit_gqa_reduce_n_vals(b, wg_reduce, &reduce_bases, lid, partials, false);
                    if let Some(smem_p) = smem_probs {
                        let is_t0 = b.u_eq(lid, c0);
                        b.emit_if(is_t0, |b| {
                            for (&dot, &s_base) in dots.iter().zip(&score_bases) {
                                let scaled = b.fmul_nc(dot, scale);
                                let dst = b.uadd(s_base, tk);
                                b.store_wg_f32(smem_p, dst, scaled);
                            }
                        });
                    } else {
                        let is_my_tk = b.u_eq(lid, tk);
                        b.emit_if(is_my_tk, |b| {
                            for (&dot, &sv) in dots.iter().zip(&score_vars) {
                                let scaled = b.fmul_nc(dot, scale);
                                b.store_var(sv, scaled);
                            }
                        });
                    }
                });

                if smem_probs.is_some() {
                    b.workgroup_barrier();
                }

                let active_tk = b.u_lt(lid, tile_len);
                for g in 0_usize..3 {
                    let raw_score = if let Some(smem_p) = smem_probs {
                        let s_idx = b.uadd(score_bases[g], lid);
                        let loaded = b.load_wg_f32(smem_p, s_idx);
                        b.select(b.f32_t, active_tk, loaded, f_neg_inf)
                    } else {
                        let s = b.load_var_f32(score_vars[g]);
                        b.select(b.f32_t, active_tk, s, f_neg_inf)
                    };
                    let tile_max = emit_gqa_reduce_n_vals(
                        b,
                        wg_reduce,
                        &[reduce_bases[g]],
                        lid,
                        [raw_score],
                        true,
                    )[0];

                    let m_old = b.load_var_f32(m_vars[g]);
                    let max_cand = b.f_max(m_old, tile_max);
                    let m_new = b.select(b.f32_t, is_first_tile, tile_max, max_cand);
                    let diff_m = b.fsub_nc(m_old, m_new);
                    let alpha_raw = b.f_exp(diff_m);
                    let alpha = b.select(b.f32_t, is_first_tile, f_zero, alpha_raw);
                    b.store_var(m_vars[g], m_new);

                    let shifted = b.fsub_nc(raw_score, m_new);
                    let e_raw = b.f_exp(shifted);
                    let e = b.select(b.f32_t, active_tk, e_raw, f_zero);
                    if let Some(smem_p) = smem_probs {
                        let dst = b.uadd(score_bases[g], lid);
                        b.store_wg_f32(smem_p, dst, e);
                    } else {
                        b.store_var(score_vars[g], e);
                    }

                    let tile_sum =
                        emit_gqa_reduce_n_vals(b, wg_reduce, &[reduce_bases[g]], lid, [e], false)
                            [0];
                    let l_old = b.load_var_f32(l_vars[g]);
                    let l_scaled = b.fmul_nc(l_old, alpha);
                    let l_new = b.fadd_nc(l_scaled, tile_sum);
                    b.store_var(l_vars[g], l_new);
                    for &ov in &o_vars[g] {
                        let cur_o = b.load_var_f32(ov);
                        let rescaled = b.fmul_nc(cur_o, alpha);
                        b.store_var(ov, rescaled);
                    }
                }
                if smem_probs.is_some() {
                    b.workgroup_barrier();
                }

                b.emit_for_range(c0, tile_len, c1, |b, tk| {
                    let k_idx = b.uadd(k_start, tk);
                    let v_off = b.umul(k_idx, kv_vec_stride);
                    let v_vec_base = b.uadd(v_off, kv_head_vec_off);
                    let v_vals = load_kv_uvec4(b, v_buf, v_vec_base);
                    for g in 0_usize..3 {
                        let p = if let Some(smem_p) = smem_probs {
                            let p_idx = b.uadd(score_bases[g], tk);
                            b.load_wg_f32(smem_p, p_idx)
                        } else {
                            let prob_lane = b.load_var_f32(score_vars[g]);
                            b.subgroup_shuffle(b.f32_t, prob_lane, tk)
                        };
                        for (&ov, &vv) in o_vars[g].iter().zip(&v_vals) {
                            let prod = b.fmul_nc(p, vv);
                            let prev = b.load_var_f32(ov);
                            let next = b.fadd_nc(prev, prod);
                            b.store_var(ov, next);
                        }
                    }
                });

                if smem_probs.is_some() {
                    let next_start = b.uadd(k_start, c64);
                    let has_more = b.u_lt(next_start, split_end);
                    b.emit_if(has_more, |b| {
                        b.workgroup_barrier();
                    });
                }
            });
        });

        let f_one = b.const_f32(1.0);
        for g in 0_usize..3 {
            let g_c = b.const_u32(u32::try_from(g).unwrap_or(0));
            let head = b.uadd(h_sub_start, g_c);
            if direct_output {
                let l_val = b.load_var_f32(l_vars[g]);
                let l_pos = b.f_gt(l_val, f_zero);
                let inv_raw = b.fdiv(f_one, l_val);
                let inv_l = b.select(b.f32_t, l_pos, inv_raw, f_zero);
                let out_vec_base = b.umul(head, q_vec_stride);
                let out_vec_idx = b.uadd(out_vec_base, lid);
                b.emit_if(my_in_dim, |b| {
                    let ov0 = b.load_var_f32(o_vars[g][0]);
                    let ov1 = b.load_var_f32(o_vars[g][1]);
                    let ov2 = b.load_var_f32(o_vars[g][2]);
                    let ov3 = b.load_var_f32(o_vars[g][3]);
                    let o0 = b.fmul_nc(ov0, inv_l);
                    let o1 = b.fmul_nc(ov1, inv_l);
                    let o2 = b.fmul_nc(ov2, inv_l);
                    let o3 = b.fmul_nc(ov3, inv_l);
                    let out_vec = b.composite_construct(b.vec4f32_t, &[o0, o1, o2, o3]);
                    b.store_sb_vec4(partial_buf, out_vec_idx, out_vec);
                });
            } else {
                let slot_idx = b.uadd(split_head_base, head);
                let slot_base = b.umul(slot_idx, slot_stride);
                let elem_base = b.uadd(slot_base, my_d0);
                b.emit_if(my_in_dim, |b| {
                    for (comp, &ov) in o_vars[g].iter().enumerate() {
                        let comp_c = b.const_u32(u32::try_from(comp).unwrap_or(0));
                        let val = b.load_var_f32(ov);
                        let idx = b.uadd(elem_base, comp_c);
                        b.store_sb_f32(partial_buf, idx, val);
                    }
                });
                let is_t0 = b.u_eq(lid, c0);
                b.emit_if(is_t0, |b| {
                    let m_idx = b.uadd(slot_base, head_dim);
                    let l_idx = b.uadd(m_idx, c1);
                    let m_val = b.load_var_f32(m_vars[g]);
                    let l_val = b.load_var_f32(l_vars[g]);
                    b.store_sb_f32(partial_buf, m_idx, m_val);
                    b.store_sb_f32(partial_buf, l_idx, l_val);
                });
            }
        }
    });

    b.finish()
}

/// Emits `FlashDecoding` Split-K combine SPIR-V 1.6 words (`[num_splits, num_heads, head_dim + 2] -> [num_heads, head_dim]`).
///
/// Precomputes `scale_s = exp(m_s - m_global)` once per split in shared memory and uses `vec4`
/// accumulation/stores when `head_dim % 4 == 0`.
///
/// Bindings: `0` read-only `partial_in` (`f32`), `1` writable `out` (`f32`).
/// Push constants (`3 × u32`): `[num_heads, head_dim, num_splits]`.
/// Dispatch: `(num_heads, 1, 1)`.
#[must_use]
pub fn attn_flash_decode_combine_f32() -> Vec<u32> {
    emit_attn_flash_combine_f32(FlashCombine::Decode)
}

// For the batched graph, a zero split push constant selects the live count
// from the same host buffer as the indirect partial dispatch. Staged tiles
// still specify the exact count directly without modifying that buffer.
pub(crate) fn attn_flash_decode_combine_with_params_f32() -> Vec<u32> {
    emit_attn_flash_combine_f32(FlashCombine::DecodeParameters)
}

/// Emits multi-token speculative-verify `FlashDecoding` partial combination (`F32` accumulators).
///
/// Bindings: `0` read-only `partials` (`f32`), `1` writable `out` (`f32`).
/// Push constants (`3 × u32`): `[num_heads, head_dim, num_splits]`.
/// Dispatch: `(num_heads, query_len, 1)`.
#[must_use]
pub fn attn_flash_verify_combine_f32() -> Vec<u32> {
    emit_attn_flash_combine_f32(FlashCombine::Verify)
}

/// Emits Split-K GQA-6 speculative-verify `FlashDecoding` partial kernel (`N = 1..=8`, packed FP16 KV).
///
/// Reuses `build_flash_gqa6_context` and `emit_flash_gqa6_tile_range` per speculative query token
/// `qi = wid.z`, preserving `f32` precision for `Q·K`, probabilities `P`, and output accumulators
/// `O`. Writes partial `[token, split, head, head_dim + 2]` slices for [`attn_flash_verify_combine_f32`].
///
/// Bindings: `0` `Q` (`f32`), `1` `K` (`u32`), `2` `V` (`u32`), `3` `partials` (`f32`).
/// Push constants (`9 × u32`): `[query_len, total_seq, past_len, num_heads, num_kv_heads, head_dim, scale_bits, causal, num_splits]`.
/// Dispatch: `(num_splits, num_kv_heads, query_len)`.
#[must_use]
pub fn attn_flash_gqa6_verify_splitk_f16kv_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 9);
    let push_var = push_var.unwrap_or(0);
    let q_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let k_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadOnly);
    let v_buf = b.storage_buffer(2, ElemType::U32, AccessMode::ReadOnly);
    let partial_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let smem_probs = b.workgroup_f32_array(ATTN_FUSED_GQA6_RATIO * WORKGROUP_X);
    let wg_reduce =
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(ATTN_FUSED_GQA6_RATIO * WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let split_id = b.load_input_component(wid_vec, 0);
    let kv_h = b.load_input_component(wid_vec, 1);
    let qi = b.load_input_component(wid_vec, 2);

    let query_len = b.load_push(push_var, 0);
    let total_seq = b.load_push(push_var, 1);
    let past_len = b.load_push(push_var, 2);
    let num_heads = b.load_push(push_var, 3);
    let num_kv_heads = b.load_push(push_var, 4);
    let head_dim = b.load_push(push_var, 5);
    let scale_bits = b.load_push(push_var, 6);
    let causal = b.load_push(push_var, 7);
    let num_splits = b.load_push(push_var, 8);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let q_ok = b.u_lt(qi, query_len);
    let kv_ok = b.u_lt(kv_h, num_kv_heads);
    let sp_ok = b.u_lt(split_id, num_splits);
    let q_kv_ok = b.logical_and(q_ok, kv_ok);
    let in_bounds = b.logical_and(q_kv_ok, sp_ok);

    b.emit_if(in_bounds, |b| {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c6 = b.const_u32(ATTN_FUSED_GQA6_RATIO);
        let c64 = b.const_u32(WORKGROUP_X);

        let valid_len = attn_valid_len(b, qi, past_len, total_seq, causal);
        let splits_m1 = b.usub(num_splits, c1);
        let num = b.uadd(valid_len, splits_m1);
        let chunk = b.udiv(num, num_splits);
        let split_start = b.umul(split_id, chunk);
        let split_end_raw = b.uadd(split_start, chunk);
        let end_lt = b.u_lt(split_end_raw, valid_len);
        let split_end = b.select(b.u32_t, end_lt, split_end_raw, valid_len);
        let has_work = b.u_lt(split_start, split_end);

        let ctx = build_flash_gqa6_context(
            b,
            q_buf,
            k_buf,
            v_buf,
            smem_probs,
            wg_reduce,
            lid,
            kv_h,
            qi,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
        );
        b.emit_if(has_work, |b| {
            emit_flash_gqa6_tile_range(b, &ctx, split_start, split_end);
        });

        let slot_stride = b.uadd(head_dim, c2);
        let tok_splits = b.umul(qi, num_splits);
        let tok_split_id = b.uadd(tok_splits, split_id);
        let split_head_base = b.umul(tok_split_id, num_heads);
        let h_group_start = b.umul(kv_h, c6);

        for g in 0_usize..6 {
            let g_c = b.const_u32(u32::try_from(g).unwrap_or(0));
            let head = b.uadd(h_group_start, g_c);
            let slot_idx = b.uadd(split_head_base, head);
            let slot_base = b.umul(slot_idx, slot_stride);

            for p in 0_u32..2 {
                let word_off = if p == 0 { lid } else { b.uadd(lid, c64) };
                let in_dim = b.u_lt(word_off, ctx.half_dim);
                b.emit_if(in_dim, |b| {
                    let d0 = b.ushl(word_off, c1);
                    let d1 = b.uadd(d0, c1);
                    let base_idx = usize::try_from(p * 2).unwrap_or(0);
                    let v0 = b.load_var_f32(ctx.o_vars[g][base_idx]);
                    let v1 = b.load_var_f32(ctx.o_vars[g][base_idx + 1]);
                    let i0 = b.uadd(slot_base, d0);
                    let i1 = b.uadd(slot_base, d1);
                    b.store_sb_f32(partial_buf, i0, v0);
                    b.store_sb_f32(partial_buf, i1, v1);
                });
            }
            let is_t0 = b.u_eq(lid, c0);
            b.emit_if(is_t0, |b| {
                let m_idx = b.uadd(slot_base, head_dim);
                let l_idx = b.uadd(m_idx, c1);
                let m_val = b.load_var_f32(ctx.m_vars[g]);
                let l_val = b.load_var_f32(ctx.l_vars[g]);
                b.store_sb_f32(partial_buf, m_idx, m_val);
                b.store_sb_f32(partial_buf, l_idx, l_val);
            });
        }
    });

    b.finish()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlashCombine {
    Decode,
    DecodeParameters,
    Verify,
}

#[expect(
    clippy::too_many_lines,
    reason = "Precomputes per-split softmax scales in LDS and combines partial outputs via vec4 or scalar paths."
)]
fn emit_attn_flash_combine_f32(mode: FlashCombine) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let partial_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let params = (mode == FlashCombine::DecodeParameters)
        .then(|| b.storage_buffer(2, ElemType::U32, AccessMode::ReadOnly));
    // [0..MAX_DECODE_SPLITS): scale_s, [MAX_DECODE_SPLITS..2*MAX_DECODE_SPLITS): l_s * scale_s.
    let smem_scale = b.workgroup_f32_array(ATTN_FLASH_GQA6_MAX_DECODE_SPLITS * 2);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let head = b.load_input_component(wid_vec, 0);
    let tok = (mode == FlashCombine::Verify).then(|| b.load_input_component(wid_vec, 1));

    let num_heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);
    let pushed_splits = b.load_push(push_var, 2);
    let num_splits = params.map_or(pushed_splits, |buf| {
        let zero = b.const_u32(0);
        let split_index = b.const_u32(3);
        let dynamic = b.u_eq(pushed_splits, zero);
        let live = b.load_sb_u32(buf, split_index);
        b.select(b.u32_t, dynamic, live, pushed_splits)
    });

    let head_ok = b.u_lt(head, num_heads);
    b.emit_if(head_ok, |b| {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c3 = b.const_u32(3);
        let c32 = b.const_u32(ATTN_FLASH_GQA6_MAX_DECODE_SPLITS);
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);
        let f_one = b.const_f32(1.0);
        let f_neg_inf = b.const_f32(-1e38_f32);

        let slot_stride = b.uadd(head_dim, c2);
        let head_slot_stride = b.umul(num_heads, slot_stride);
        let head_off = b.umul(head, slot_stride);
        let tok_partial_off = tok.map_or(c0, |t| {
            let split_head_stride = b.umul(num_splits, head_slot_stride);
            b.umul(t, split_head_stride)
        });
        let tok_head_off = b.uadd(tok_partial_off, head_off);

        let m_global_var = b.local_f32_var();
        b.store_var(m_global_var, f_neg_inf);
        b.emit_for_range(c0, num_splits, c1, |b, s| {
            let s_off = b.umul(s, head_slot_stride);
            let slot_base = b.uadd(s_off, tok_head_off);
            let m_idx = b.uadd(slot_base, head_dim);
            let l_idx = b.uadd(m_idx, c1);
            let m_s = b.load_sb_f32(partial_buf, m_idx);
            let l_s = b.load_sb_f32(partial_buf, l_idx);
            let l_pos = b.f_gt(l_s, f_zero);
            let m_cur = b.load_var_f32(m_global_var);
            let m_max = b.f_max(m_cur, m_s);
            let m_next = b.select(b.f32_t, l_pos, m_max, m_cur);
            b.store_var(m_global_var, m_next);
        });
        let m_global = b.load_var_f32(m_global_var);

        let s_lt_splits = b.u_lt(lid, num_splits);
        let s_lt_max = b.u_lt(lid, c32);
        let active_split = b.logical_and(s_lt_splits, s_lt_max);
        b.emit_if(active_split, |b| {
            let s_off = b.umul(lid, head_slot_stride);
            let slot_base = b.uadd(s_off, tok_head_off);
            let m_idx = b.uadd(slot_base, head_dim);
            let l_idx = b.uadd(m_idx, c1);
            let m_s = b.load_sb_f32(partial_buf, m_idx);
            let l_s = b.load_sb_f32(partial_buf, l_idx);
            let l_pos = b.f_gt(l_s, f_zero);
            let diff_m = b.fsub_nc(m_s, m_global);
            let scale_raw = b.f_exp(diff_m);
            let scale_s = b.select(b.f32_t, l_pos, scale_raw, f_zero);
            let w_raw = b.fmul_nc(l_s, scale_s);
            let w_s = b.select(b.f32_t, l_pos, w_raw, f_zero);
            b.store_wg_f32(smem_scale, lid, scale_s);
            let w_dst = b.uadd(lid, c32);
            b.store_wg_f32(smem_scale, w_dst, w_s);
        });
        b.workgroup_barrier();

        let l_global_var = b.local_f32_var();
        b.store_var(l_global_var, f_zero);
        let capped_lt = b.u_lt(num_splits, c32);
        let split_count = b.select(b.u32_t, capped_lt, num_splits, c32);
        b.emit_for_range(c0, split_count, c1, |b, s| {
            let w_idx = b.uadd(s, c32);
            let w_s = b.load_wg_f32(smem_scale, w_idx);
            let prev = b.load_var_f32(l_global_var);
            let next = b.fadd_nc(prev, w_s);
            b.store_var(l_global_var, next);
        });
        let l_global = b.load_var_f32(l_global_var);
        let l_pos = b.f_gt(l_global, f_zero);
        let inv_raw = b.fdiv(f_one, l_global);
        let inv_l = b.select(b.f32_t, l_pos, inv_raw, f_zero);

        let tok_out_head = tok.map_or(head, |t| {
            let th = b.umul(t, num_heads);
            b.uadd(th, head)
        });
        let out_base = b.umul(tok_out_head, head_dim);
        let dim_rem4 = b.uand(head_dim, c3);
        let is_vec4 = b.u_eq(dim_rem4, c0);
        b.emit_if_else(
            is_vec4,
            |b| {
                let vec_cnt = b.ushr(head_dim, c2);
                let vec_zero =
                    b.composite_construct(b.vec4f32_t, &[f_zero, f_zero, f_zero, f_zero]);
                let inv_l_vec = b.composite_construct(b.vec4f32_t, &[inv_l, inv_l, inv_l, inv_l]);
                b.emit_for_range(lid, vec_cnt, c64, |b, v_idx| {
                    let d = b.ushl(v_idx, c2);
                    let acc_var = b.local_vec4_var();
                    b.store_var(acc_var, vec_zero);
                    b.emit_for_range(c0, split_count, c1, |b, s| {
                        let scale_s = b.load_wg_f32(smem_scale, s);
                        let scale_vec = b.composite_construct(
                            b.vec4f32_t,
                            &[scale_s, scale_s, scale_s, scale_s],
                        );
                        let s_off = b.umul(s, head_slot_stride);
                        let slot_base = b.uadd(s_off, tok_head_off);
                        let elem_base = b.uadd(slot_base, d);
                        let o0 = b.load_sb_f32(partial_buf, elem_base);
                        let i1 = b.uadd(elem_base, c1);
                        let o1 = b.load_sb_f32(partial_buf, i1);
                        let i2 = b.uadd(elem_base, c2);
                        let o2 = b.load_sb_f32(partial_buf, i2);
                        let i3 = b.uadd(elem_base, c3);
                        let o3 = b.load_sb_f32(partial_buf, i3);
                        let o_vec = b.composite_construct(b.vec4f32_t, &[o0, o1, o2, o3]);
                        let contrib = b.fmul_vec4_nc(o_vec, scale_vec);
                        let prev = b.load_var_vec4(acc_var);
                        let next = b.fadd_vec4_nc(prev, contrib);
                        b.store_var(acc_var, next);
                    });
                    let acc_total = b.load_var_vec4(acc_var);
                    let out_vec = b.fmul_vec4_nc(acc_total, inv_l_vec);
                    let out_elem_base = b.uadd(out_base, d);
                    for comp in 0_u32..4 {
                        let comp_c = b.const_u32(comp);
                        let out_val = b.composite_extract(b.f32_t, out_vec, comp);
                        let out_idx = b.uadd(out_elem_base, comp_c);
                        b.store_sb_f32(out_buf, out_idx, out_val);
                    }
                });
            },
            |b| {
                b.emit_for_range(lid, head_dim, c64, |b, d| {
                    let acc_var = b.local_f32_var();
                    b.store_var(acc_var, f_zero);
                    b.emit_for_range(c0, split_count, c1, |b, s| {
                        let scale_s = b.load_wg_f32(smem_scale, s);
                        let s_off = b.umul(s, head_slot_stride);
                        let slot_base = b.uadd(s_off, tok_head_off);
                        let o_idx = b.uadd(slot_base, d);
                        let o_s = b.load_sb_f32(partial_buf, o_idx);
                        let contrib = b.fmul_nc(o_s, scale_s);
                        let prev = b.load_var_f32(acc_var);
                        let next = b.fadd_nc(prev, contrib);
                        b.store_var(acc_var, next);
                    });
                    let acc_total = b.load_var_f32(acc_var);
                    let final_val = b.fmul_nc(acc_total, inv_l);
                    let out_idx = b.uadd(out_base, d);
                    b.store_sb_f32(out_buf, out_idx, final_val);
                });
            },
        );
    });

    b.finish()
}

fn emit_load_kv_f32(b: &mut ShaderBuilder, buf: u32, elem_idx: u32, f16_kv: bool) -> u32 {
    if !f16_kv {
        return b.load_sb_f32(buf, elem_idx);
    }
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let word_idx = b.ushr(elem_idx, c1);
    let lane = b.uand(elem_idx, c1);
    let is_hi = b.u_ne(lane, c0);
    let packed = b.load_sb_u32(buf, word_idx);
    let (lo, hi) = b.unpack_half_pair(packed);
    b.select(b.f32_t, is_hi, hi, lo)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares F32 and packed-FP16 QK^T dot product emission cleanly."
)]
fn emit_dot_qk_row(
    b: &mut ShaderBuilder,
    q_buf: u32,
    q_base: u32,
    k_buf: u32,
    k_base: u32,
    head_dim: u32,
    scale: u32,
    f16_kv: bool,
) -> u32 {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let f_zero = b.const_f32(0.0);
    let acc_var = b.local_f32_var();
    b.store_var(acc_var, f_zero);
    if f16_kv {
        let c2 = b.const_u32(2);
        let c_even_mask = b.const_u32(!1_u32);
        let k_odd_bit = b.uand(k_base, c1);
        let k_even_aligned = b.u_eq(k_odd_bit, c0);
        let even_end = b.uand(head_dim, c_even_mask);
        b.emit_if_else(
            k_even_aligned,
            |b| {
                b.emit_for_range(c0, even_end, c2, |b, d| {
                    let q_idx0 = b.uadd(q_base, d);
                    let q_idx1 = b.uadd(q_idx0, c1);
                    let k_elem0 = b.uadd(k_base, d);
                    let k_word = b.ushr(k_elem0, c1);
                    let packed = b.load_sb_u32(k_buf, k_word);
                    let (k0, k1) = b.unpack_half_pair(packed);
                    let q0 = b.load_sb_f32(q_buf, q_idx0);
                    let q1 = b.load_sb_f32(q_buf, q_idx1);
                    let prod0 = b.fmul_nc(q0, k0);
                    let acc0 = b.load_var_f32(acc_var);
                    let acc1 = b.fadd_nc(acc0, prod0);
                    let prod1 = b.fmul_nc(q1, k1);
                    let acc2 = b.fadd_nc(acc1, prod1);
                    b.store_var(acc_var, acc2);
                });
                let has_tail = b.u_lt(even_end, head_dim);
                b.emit_if(has_tail, |b| {
                    let q_idx = b.uadd(q_base, even_end);
                    let k_elem = b.uadd(k_base, even_end);
                    let qv = b.load_sb_f32(q_buf, q_idx);
                    let kv = emit_load_kv_f32(b, k_buf, k_elem, true);
                    let prod = b.fmul_nc(qv, kv);
                    let prev = b.load_var_f32(acc_var);
                    let next = b.fadd_nc(prev, prod);
                    b.store_var(acc_var, next);
                });
            },
            |b| {
                b.emit_for_range(c0, head_dim, c1, |b, d| {
                    let q_idx = b.uadd(q_base, d);
                    let k_elem = b.uadd(k_base, d);
                    let qv = b.load_sb_f32(q_buf, q_idx);
                    let kv = emit_load_kv_f32(b, k_buf, k_elem, true);
                    let prod = b.fmul_nc(qv, kv);
                    let prev = b.load_var_f32(acc_var);
                    let next = b.fadd_nc(prev, prod);
                    b.store_var(acc_var, next);
                });
            },
        );
    } else {
        b.emit_for_range(c0, head_dim, c1, |b, d| {
            let q_idx = b.uadd(q_base, d);
            let k_idx = b.uadd(k_base, d);
            let qv = b.load_sb_f32(q_buf, q_idx);
            let kv = b.load_sb_f32(k_buf, k_idx);
            let prod = b.fmul_nc(qv, kv);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc_var, next);
        });
    }
    let acc_v = b.load_var_f32(acc_var);
    b.fmul_nc(scale, acc_v)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares RMSNorm emission cleanly across standalone, fused residual, and gated RMSNorm kernels."
)]
fn emit_rms_norm_workgroup_body(
    b: &mut ShaderBuilder,
    in_buf: u32,
    res_update: Option<(u32, u32)>,
    gate_mul: Option<(u32, bool)>,
    w_buf: u32,
    out_buf: u32,
    wg_reduce: Option<u32>,
    dim: u32,
    eps_bits: u32,
) {
    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 1);

    let c0 = b.const_u32(0);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let eps = b.bitcast(b.f32_t, eps_bits);

    let dim_ok = b.u_ne(dim, c0);
    b.emit_if(dim_ok, |b| {
        let base = b.umul(row, dim);
        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);

        b.emit_for_range(lid, dim, c64, |b, i| {
            let idx = b.uadd(base, i);
            let val = if let Some((res_buf, delta_buf)) = res_update {
                let r = b.load_sb_f32(res_buf, idx);
                let d = b.load_sb_f32(delta_buf, idx);
                let updated = b.fadd_nc(r, d);
                b.store_sb_f32(res_buf, idx, updated);
                updated
            } else {
                b.load_sb_f32(in_buf, idx)
            };
            let sq = b.fmul_nc(val, val);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, sq);
            b.store_var(acc_var, next);
        });

        let partial = b.load_var_f32(acc_var);
        let sum_sq = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

        let dim_f = b.u32_to_f32(dim);
        let mean = b.fdiv(sum_sq, dim_f);
        let mean_eps = b.fadd_nc(mean, eps);
        let denom = b.f_sqrt(mean_eps);
        let scale = b.fdiv(f_one, denom);

        let read_buf = res_update.map_or(in_buf, |(res_buf, _)| res_buf);
        b.emit_for_range(lid, dim, c64, |b, i| {
            let idx = b.uadd(base, i);
            let v = b.load_sb_f32(read_buf, idx);
            let w = b.load_sb_f32(w_buf, i);
            let scaled = b.fmul_nc(v, scale);
            let normed = b.fmul_nc(scaled, w);
            let final_v = if let Some((gate_buf, pinned)) = gate_mul {
                let g = b.load_sb_f32(gate_buf, idx);
                emit_silu_mul(b, g, normed, pinned)
            } else {
                normed
            };
            b.store_sb_f32(out_buf, idx, final_v);
        });
    });
}

/// Emits GPU `RMSNorm` SPIR-V 1.6 words (`out[r, i] = input[r, i] * rsqrt(mean(x^2) + eps) * weight[i]`).
///
/// Bindings: `0` read-only `input` (`f32`), `1` read-only `weight` (`f32`), `2` writable `out` (`f32`).
/// Push constants (`2 × u32`): `[dim, eps_bits]`. Dispatch: `(1, rows, 1)` (`rows = 1` or `num_heads`).
#[must_use]
pub fn rms_norm_f32() -> Vec<u32> {
    rms_norm_f32_with_subgroup(false)
}

/// Emits GPU `RMSNorm` SPIR-V 1.6 words with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn rms_norm_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let dim = b.load_push(push_var, 0);
    let eps_bits = b.load_push(push_var, 1);
    emit_rms_norm_workgroup_body(
        &mut b, in_buf, None, None, w_buf, out_buf, wg_reduce, dim, eps_bits,
    );

    b.finish()
}

/// Emits batched multi-token `RMSNorm` SPIR-V 1.6 words (`[T, dim]`).
///
/// Bindings: `0` read-only `input` (`f32`), `1` read-only `weight` (`f32`), `2` writable `out` (`f32`).
/// Push constants (`2 × u32`): `[dim, eps_bits]`. Dispatch: `(1, rows, 1)`.
#[must_use]
pub fn rms_norm_batched_f32() -> Vec<u32> {
    rms_norm_f32()
}

/// Emits fused `RMSNorm(input, weight) * silu(gate)` SPIR-V 1.6 words for single and batched tokens.
///
/// Bindings: `0` read-only `input` (`f32`), `1` read-only `weight` (`f32`),
/// `2` read-only `gate` (`f32`), `3` writable `out` (`f32`).
/// Push constants (`2 × u32`): `[dim, eps_bits]`. Dispatch: `(1, rows, 1)`.
#[must_use]
pub fn gated_rms_norm_f32(pinned: bool) -> Vec<u32> {
    gated_rms_norm_f32_with_subgroup(pinned, false)
}

/// Emits fused `RMSNorm(input, weight) * silu(gate)` SPIR-V 1.6 words with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn gated_rms_norm_f32_with_subgroup(pinned: bool, use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let gate_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let dim = b.load_push(push_var, 0);
    let eps_bits = b.load_push(push_var, 1);
    emit_rms_norm_workgroup_body(
        &mut b,
        in_buf,
        None,
        Some((gate_buf, pinned)),
        w_buf,
        out_buf,
        wg_reduce,
        dim,
        eps_bits,
    );

    b.finish()
}

/// Emits fused in-place residual update + `RMSNorm` SPIR-V 1.6 words (`residual += delta; norm_out = rms_norm(residual)`).
///
/// Bindings: `0` read-write `residual_inout` (`f32`), `1` read-only `delta` (`f32`),
/// `2` read-only `weight` (`f32`), `3` writable `norm_out` (`f32`).
/// Push constants (`2 × u32`): `[dim, eps_bits]`. Dispatch: `(1, rows, 1)`.
#[must_use]
pub fn add_rms_norm_f32() -> Vec<u32> {
    add_rms_norm_f32_with_subgroup(false)
}

/// Emits fused residual update + `RMSNorm` SPIR-V 1.6 words with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn add_rms_norm_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let res_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let delta_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let dim = b.load_push(push_var, 0);
    let eps_bits = b.load_push(push_var, 1);
    emit_rms_norm_workgroup_body(
        &mut b,
        res_buf,
        Some((res_buf, delta_buf)),
        None,
        w_buf,
        out_buf,
        wg_reduce,
        dim,
        eps_bits,
    );

    b.finish()
}

/// Emits batched multi-token fused residual update + `RMSNorm` SPIR-V 1.6 words (`[T, dim]`).
///
/// Bindings: `0` read-write `residual_inout` (`f32`), `1` read-only `delta` (`f32`),
/// `2` read-only `weight` (`f32`), `3` writable `norm_out` (`f32`).
/// Push constants (`2 × u32`): `[dim, eps_bits]`. Dispatch: `(1, rows, 1)`.
#[must_use]
pub fn add_rms_norm_batched_f32() -> Vec<u32> {
    add_rms_norm_f32()
}

fn sum_vec4_components(b: &mut ShaderBuilder, v: u32) -> u32 {
    let c0 = b.composite_extract(b.f32_t, v, 0);
    let c1 = b.composite_extract(b.f32_t, v, 1);
    let c2 = b.composite_extract(b.f32_t, v, 2);
    let c3 = b.composite_extract(b.f32_t, v, 3);
    let s01 = b.fadd_nc(c0, c1);
    let s23 = b.fadd_nc(c2, c3);
    b.fadd_nc(s01, s23)
}

fn emit_wg_reduce_256_sum(b: &mut ShaderBuilder, wg_reduce: u32, lid: u32, val: u32) -> u32 {
    emit_wg_reduce_sum(b, wg_reduce, lid, val, false)
}

fn emit_wg_reduce_512_sum(b: &mut ShaderBuilder, wg_reduce: u32, flat_lid: u32, val: u32) -> u32 {
    emit_wg_reduce_sum(b, wg_reduce, flat_lid, val, true)
}

fn emit_wg_reduce_sum(
    b: &mut ShaderBuilder,
    wg_reduce: u32,
    flat_lid: u32,
    val: u32,
    is_512: bool,
) -> u32 {
    let c0 = b.const_u32(0);
    if b.uses_subgroup_shuffle() {
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c3 = b.const_u32(3);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);
        let wave_id = b.ushr(flat_lid, c6);
        let sub_lane = b.uand(flat_lid, c63);
        let mut cur = val;
        for mask in [32_u32, 16, 8, 4, 2, 1] {
            let other = b.subgroup_shuffle_xor(b.f32_t, cur, mask);
            cur = b.fadd_nc(cur, other);
        }
        let is_lane0 = b.u_eq(sub_lane, c0);
        b.emit_if(is_lane0, |b| {
            b.store_wg_f32(wg_reduce, wave_id, cur);
        });
        b.workgroup_barrier();
        let w0 = b.load_wg_f32(wg_reduce, c0);
        let w1 = b.load_wg_f32(wg_reduce, c1);
        let w2 = b.load_wg_f32(wg_reduce, c2);
        let w3 = b.load_wg_f32(wg_reduce, c3);
        let s01 = b.fadd_nc(w0, w1);
        let s23 = b.fadd_nc(w2, w3);
        let low4 = b.fadd_nc(s01, s23);
        if !is_512 {
            return low4;
        }
        let c4 = b.const_u32(4);
        let c5 = b.const_u32(5);
        let c6_b = b.const_u32(6);
        let c7 = b.const_u32(7);
        let w4 = b.load_wg_f32(wg_reduce, c4);
        let w5 = b.load_wg_f32(wg_reduce, c5);
        let w6 = b.load_wg_f32(wg_reduce, c6_b);
        let w7 = b.load_wg_f32(wg_reduce, c7);
        let s45 = b.fadd_nc(w4, w5);
        let s67 = b.fadd_nc(w6, w7);
        let hi4 = b.fadd_nc(s45, s67);
        return b.fadd_nc(low4, hi4);
    }

    b.store_wg_f32(wg_reduce, flat_lid, val);
    b.workgroup_barrier();
    let strides: &[u32] = if is_512 {
        &[256, 128, 64, 32, 16, 8, 4, 2, 1]
    } else {
        &[128, 64, 32, 16, 8, 4, 2, 1]
    };
    for &stride in strides {
        let sc = b.const_u32(stride);
        let active = b.u_lt(flat_lid, sc);
        b.emit_if(active, |b| {
            let other_idx = b.uadd(flat_lid, sc);
            let other = b.load_wg_f32(wg_reduce, other_idx);
            let cur = b.load_wg_f32(wg_reduce, flat_lid);
            let sum = b.fadd_nc(cur, other);
            b.store_wg_f32(wg_reduce, flat_lid, sum);
        });
        b.workgroup_barrier();
    }
    b.load_wg_f32(wg_reduce, c0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares multi-wave vec4 RMSNorm emission across standalone and fused residual+Hadamard kernels."
)]
fn emit_rms_norm_vec4_workgroup_body_with<F>(
    b: &mut ShaderBuilder,
    in_buf: u32,
    res_update: Option<(u32, u32)>,
    w_buf: u32,
    out_buf: u32,
    wg_reduce: u32,
    dim: u32,
    eps_bits: u32,
    require_block1024: bool,
    emit_normed: F,
) where
    F: FnOnce(&mut ShaderBuilder, u32, u32, u32, &[u32; MAX_RMS_NORM_VEC4_CHUNKS], u32),
{
    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 1);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let align_mask = b.const_u32(if require_block1024 { 1023 } else { 3 });
    let max_dim_c = b.const_u32(u32::try_from(MAX_RMS_NORM_VEC4_DIM).unwrap_or(8192));
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let eps = b.bitcast(b.f32_t, eps_bits);

    let dim_nz = b.u_ne(dim, c0);
    let dim_mod = b.uand(dim, align_mask);
    let dim_aligned = b.u_eq(dim_mod, c0);
    let dim_bounded = b.u_ge(max_dim_c, dim);
    let dim_ok0 = b.logical_and(dim_nz, dim_aligned);
    let dim_ok = b.logical_and(dim_ok0, dim_bounded);

    b.emit_if(dim_ok, |b| {
        let vec_dim = b.ushr(dim, c2);
        let row_vec_base = b.umul(row, vec_dim);
        let cached_vars: [u32; MAX_RMS_NORM_VEC4_CHUNKS] =
            std::array::from_fn(|_| b.local_vec4_var());
        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);

        for (chunk, &cache_var) in cached_vars.iter().enumerate() {
            let chunk_off = u32::try_from(chunk).unwrap_or(0) * RMS_NORM_VEC4_WG_X;
            let vi = if chunk_off == 0 {
                lid
            } else {
                let off_c = b.const_u32(chunk_off);
                b.uadd(lid, off_c)
            };
            let in_range = b.u_lt(vi, vec_dim);
            b.emit_if(in_range, |b| {
                let idx = b.uadd(row_vec_base, vi);
                let val_vec = if let Some((res_buf, delta_buf)) = res_update {
                    let r = b.load_sb_vec4(res_buf, idx);
                    let d = b.load_sb_vec4(delta_buf, idx);
                    b.fadd_vec4_nc(r, d)
                } else {
                    b.load_sb_vec4(in_buf, idx)
                };
                b.store_var(cache_var, val_vec);
                let sq_vec = b.fmul_vec4_nc(val_vec, val_vec);
                let sq_sum = sum_vec4_components(b, sq_vec);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, sq_sum);
                b.store_var(acc_var, next);
            });
        }

        // Decouple residual writeback until after all `res_buf`/`delta_buf` loads finish so
        // QGLC does not serialize multi-chunk loads behind potential store-aliasing hazards.
        if let Some((res_buf, _)) = res_update {
            for (chunk, &cache_var) in cached_vars.iter().enumerate() {
                let chunk_off = u32::try_from(chunk).unwrap_or(0) * RMS_NORM_VEC4_WG_X;
                let vi = if chunk_off == 0 {
                    lid
                } else {
                    let off_c = b.const_u32(chunk_off);
                    b.uadd(lid, off_c)
                };
                let in_range = b.u_lt(vi, vec_dim);
                b.emit_if(in_range, |b| {
                    let idx = b.uadd(row_vec_base, vi);
                    let updated = b.load_var_vec4(cache_var);
                    b.store_sb_vec4(res_buf, idx, updated);
                });
            }
        }

        let partial = b.load_var_f32(acc_var);
        let sum_sq = emit_wg_reduce_256_sum(b, wg_reduce, lid, partial);

        let dim_f = b.u32_to_f32(dim);
        let mean = b.fdiv(sum_sq, dim_f);
        let mean_eps = b.fadd_nc(mean, eps);
        let denom = b.f_sqrt(mean_eps);
        let scale = b.fdiv(f_one, denom);
        let scale_vec = b.composite_construct(b.vec4f32_t, &[scale, scale, scale, scale]);

        emit_normed(b, lid, row, vec_dim, &cached_vars, scale_vec);
        let _ = (w_buf, out_buf);
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares multi-wave vec4 RMSNorm emission across standalone and fused residual kernels."
)]
fn emit_rms_norm_vec4_workgroup_body(
    b: &mut ShaderBuilder,
    in_buf: u32,
    res_update: Option<(u32, u32)>,
    w_buf: u32,
    out_buf: u32,
    wg_reduce: u32,
    dim: u32,
    eps_bits: u32,
) {
    emit_rms_norm_vec4_workgroup_body_with(
        b,
        in_buf,
        res_update,
        w_buf,
        out_buf,
        wg_reduce,
        dim,
        eps_bits,
        false,
        |b, lid, row, vec_dim, cached_vars, scale_vec| {
            let row_vec_base = b.umul(row, vec_dim);
            for (chunk, &cache_var) in cached_vars.iter().enumerate() {
                let chunk_off = u32::try_from(chunk).unwrap_or(0) * RMS_NORM_VEC4_WG_X;
                let vi = if chunk_off == 0 {
                    lid
                } else {
                    let off_c = b.const_u32(chunk_off);
                    b.uadd(lid, off_c)
                };
                let in_range = b.u_lt(vi, vec_dim);
                b.emit_if(in_range, |b| {
                    let v_vec = b.load_var_vec4(cache_var);
                    let w_vec = b.load_sb_vec4(w_buf, vi);
                    let scaled = b.fmul_vec4_nc(v_vec, scale_vec);
                    let normed = b.fmul_vec4_nc(scaled, w_vec);
                    let idx = b.uadd(row_vec_base, vi);
                    b.store_sb_vec4(out_buf, idx, normed);
                });
            }
        },
    );
}

/// Emits multi-wave `vec4` GPU `RMSNorm` SPIR-V 1.6 words (`256` threads = 4 wave64s).
///
/// Requires `dim > 0`, `dim % 4 == 0`, and `dim <= MAX_RMS_NORM_VEC4_DIM`.
/// Bindings: `0` read-only `input` (`vec4`), `1` read-only `weight` (`vec4`), `2` writable `out` (`vec4`).
/// Push constants (`2 × u32`): `[dim, eps_bits]`. Dispatch: `(1, rows, 1)`.
#[must_use]
pub fn rms_norm_vec4_f32() -> Vec<u32> {
    rms_norm_vec4_f32_with_subgroup(false)
}

/// Emits multi-wave `vec4` GPU `RMSNorm` SPIR-V 1.6 words with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn rms_norm_vec4_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::Vec4, AccessMode::ReadWrite);
    let wg_reduce = if use_subgroup_shuffle {
        b.workgroup_f32_array(4)
    } else {
        b.workgroup_f32_array(RMS_NORM_VEC4_WG_X)
    };

    let dim = b.load_push(push_var, 0);
    let eps_bits = b.load_push(push_var, 1);
    emit_rms_norm_vec4_workgroup_body(
        &mut b, in_buf, None, w_buf, out_buf, wg_reduce, dim, eps_bits,
    );

    b.finish_with_local_size([RMS_NORM_VEC4_WG_X, 1, 1])
}

/// Emits multi-wave `vec4` fused in-place residual update + `RMSNorm` SPIR-V 1.6 words (`256` threads = 4 wave64s).
///
/// Decouples residual writeback after all `residual_inout`/`delta` `vec4` loads complete to avoid
/// load-after-store aliasing stalls while preserving `0 ULP` bit-identical arithmetic and caching
/// updated `vec4` values in registers so `norm_out` avoids a second global read of `residual_inout`.
/// Requires `dim > 0`, `dim % 4 == 0`, and `dim <= MAX_RMS_NORM_VEC4_DIM`.
/// Bindings: `0` read-write `residual_inout` (`vec4`), `1` read-only `delta` (`vec4`),
/// `2` read-only `weight` (`vec4`), `3` writable `norm_out` (`vec4`).
/// Push constants (`2 × u32`): `[dim, eps_bits]`. Dispatch: `(1, rows, 1)`.
#[must_use]
pub fn add_rms_norm_vec4_f32() -> Vec<u32> {
    add_rms_norm_vec4_f32_with_subgroup(false)
}

/// Emits multi-wave `vec4` fused residual update + `RMSNorm` SPIR-V 1.6 words with optional wave64 subgroup reduction.
#[must_use]
pub fn add_rms_norm_vec4_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let res_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadWrite);
    let delta_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(2, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::Vec4, AccessMode::ReadWrite);
    let wg_reduce = if use_subgroup_shuffle {
        b.workgroup_f32_array(4)
    } else {
        b.workgroup_f32_array(RMS_NORM_VEC4_WG_X)
    };

    let dim = b.load_push(push_var, 0);
    let eps_bits = b.load_push(push_var, 1);
    emit_rms_norm_vec4_workgroup_body(
        &mut b,
        res_buf,
        Some((res_buf, delta_buf)),
        w_buf,
        out_buf,
        wg_reduce,
        dim,
        eps_bits,
    );

    b.finish_with_local_size([RMS_NORM_VEC4_WG_X, 1, 1])
}

#[derive(Clone, Copy)]
enum FusedNormHadamardQuant {
    Q8k { pinned: bool },
    Q8_0 { pinned: bool, native_scale: bool },
}

#[expect(
    clippy::too_many_lines,
    reason = "Maintains clean single-pass SPIR-V emission for single- or dual-wave residual+RMSNorm+vec4-sign+Hadamard1024+quant."
)]
fn emit_add_rms_norm_hadamard1024_module(
    quant: FusedNormHadamardQuant,
    use_subgroup_shuffle: bool,
    use_dual_wave: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 5);
    let push_var = push_var.unwrap_or(0);
    let res_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadWrite);
    let delta_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(2, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::Vec4, AccessMode::ReadWrite);
    let sign_buf = b.storage_buffer(4, ElemType::Vec4, AccessMode::ReadOnly);
    let act_q8_buf = b.storage_buffer(5, ElemType::U32, AccessMode::ReadWrite);

    let wg_y = if use_dual_wave { 2_usize } else { 1_usize };
    let wg_y_u32 = u32::try_from(wg_y).unwrap_or(1);
    let wg_threads = RMS_NORM_VEC4_WG_X * wg_y_u32;
    let wg_waves = wg_threads / 64;
    let wg_reduce = if use_subgroup_shuffle {
        b.workgroup_f32_array(wg_waves)
    } else {
        b.workgroup_f32_array(wg_threads)
    };
    let smem = b.workgroup_u32_array(wg_y_u32 * 1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let wy = if use_dual_wave {
        b.load_input_component(lid_vec, 1)
    } else {
        b.const_u32(0)
    };
    let row = b.load_input_component(wid_vec, 1);

    let dim = b.load_push(push_var, 0);
    let eps_bits = b.load_push(push_var, 1);
    let norm_bits = b.load_push(push_var, 2);
    let has_signs = b.load_push(push_var, 3);
    let write_norm = b.load_push(push_var, 4);

    let norm = b.bitcast(b.f32_t, norm_bits);
    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c256 = b.const_u32(RMS_NORM_VEC4_WG_X);
    let c1024 = b.const_u32(1024);
    let align_mask = b.const_u32(1023);
    let max_dim_c = b.const_u32(u32::try_from(MAX_RMS_NORM_VEC4_DIM).unwrap_or(8192));
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let eps = b.bitcast(b.f32_t, eps_bits);

    let signs_active = b.u_ne(has_signs, c0);
    let write_norm_active = b.u_ne(write_norm, c0);

    let dim_nz = b.u_ne(dim, c0);
    let dim_mod = b.uand(dim, align_mask);
    let dim_aligned = b.u_eq(dim_mod, c0);
    let dim_bounded = b.u_ge(max_dim_c, dim);
    let dim_ok0 = b.logical_and(dim_nz, dim_aligned);
    let dim_ok = b.logical_and(dim_ok0, dim_bounded);

    b.emit_if(dim_ok, |b| {
        let vec_dim = b.ushr(dim, c2);
        let row_vec_base = b.umul(row, vec_dim);
        let flat_lid = if use_dual_wave {
            let hi = b.umul(wy, c256);
            b.uadd(hi, lid)
        } else {
            lid
        };
        let smem_base = use_dual_wave.then(|| b.umul(wy, c1024));

        let num_slots = MAX_RMS_NORM_VEC4_CHUNKS / wg_y;
        let cached_vars: Vec<u32> = (0..num_slots).map(|_| b.local_vec4_var()).collect();
        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);

        let slot_chunk = |b: &mut ShaderBuilder, slot: usize| -> (u32, u32, u32) {
            let base_chunk = u32::try_from(slot * wg_y).unwrap_or(0);
            if use_dual_wave {
                let chunk = if base_chunk == 0 {
                    wy
                } else {
                    let base_c = b.const_u32(base_chunk);
                    b.uadd(wy, base_c)
                };
                let chunk_off = b.umul(chunk, c256);
                let vi = b.uadd(lid, chunk_off);
                (chunk, chunk_off, vi)
            } else {
                let chunk = b.const_u32(base_chunk);
                let chunk_off_u32 = base_chunk * RMS_NORM_VEC4_WG_X;
                let chunk_off = b.const_u32(chunk_off_u32);
                let vi = if chunk_off_u32 == 0 {
                    lid
                } else {
                    b.uadd(lid, chunk_off)
                };
                (chunk, chunk_off, vi)
            }
        };

        for (slot, &cache_var) in cached_vars.iter().enumerate() {
            let (_, _, vi) = slot_chunk(b, slot);
            let in_range = b.u_lt(vi, vec_dim);
            b.emit_if(in_range, |b| {
                let idx = b.uadd(row_vec_base, vi);
                let r = b.load_sb_vec4(res_buf, idx);
                let d = b.load_sb_vec4(delta_buf, idx);
                let val_vec = b.fadd_vec4_nc(r, d);
                b.store_var(cache_var, val_vec);
                let sq_vec = b.fmul_vec4_nc(val_vec, val_vec);
                let sq_sum = sum_vec4_components(b, sq_vec);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, sq_sum);
                b.store_var(acc_var, next);
            });
        }

        // Decouple residual writeback until after all `res_buf`/`delta_buf` loads finish so
        // QGLC does not serialize multi-chunk loads behind potential store-aliasing hazards.
        for (slot, &cache_var) in cached_vars.iter().enumerate() {
            let (_, _, vi) = slot_chunk(b, slot);
            let in_range = b.u_lt(vi, vec_dim);
            b.emit_if(in_range, |b| {
                let idx = b.uadd(row_vec_base, vi);
                let updated = b.load_var_vec4(cache_var);
                b.store_sb_vec4(res_buf, idx, updated);
            });
        }

        let partial = b.load_var_f32(acc_var);
        let sum_sq = if use_dual_wave {
            emit_wg_reduce_512_sum(b, wg_reduce, flat_lid, partial)
        } else {
            emit_wg_reduce_256_sum(b, wg_reduce, lid, partial)
        };

        let dim_f = b.u32_to_f32(dim);
        let mean = b.fdiv(sum_sq, dim_f);
        let mean_eps = b.fadd_nc(mean, eps);
        let denom = b.f_sqrt(mean_eps);
        let scale = b.fdiv(f_one, denom);
        let scale_vec = b.composite_construct(b.vec4f32_t, &[scale, scale, scale, scale]);

        let elem_base = b.ushl(lid, c2);
        let val_vec_var = b.local_vec4_var();
        let chunk_vals_vars = [0_u8; 4].map(|_| b.local_f32_var());

        for (slot, &cache_var) in cached_vars.iter().enumerate() {
            let base_chunk_off_c =
                b.const_u32(u32::try_from(slot * wg_y).unwrap_or(0) * RMS_NORM_VEC4_WG_X);
            let slot_any_active = b.u_lt(base_chunk_off_c, vec_dim);
            b.emit_if(slot_any_active, |b| {
                let (chunk, chunk_off, vi) = slot_chunk(b, slot);
                let chunk_active = b.u_lt(chunk_off, vec_dim);
                for &cv in &chunk_vals_vars {
                    b.store_var(cv, f_zero);
                }
                b.emit_if(chunk_active, |b| {
                    let v_vec = b.load_var_vec4(cache_var);
                    let w_vec = b.load_sb_vec4(w_buf, vi);
                    let scaled = b.fmul_vec4_nc(v_vec, scale_vec);
                    let normed = b.fmul_vec4_nc(scaled, w_vec);
                    let idx = b.uadd(row_vec_base, vi);
                    b.emit_if(write_norm_active, |b| {
                        b.store_sb_vec4(out_buf, idx, normed);
                    });

                    b.store_var(val_vec_var, normed);
                    b.emit_if(signs_active, |b| {
                        let sign_vec = b.load_sb_vec4(sign_buf, vi);
                        let cur_vec = b.load_var_vec4(val_vec_var);
                        let signed_vec = b.fmul_vec4_nc(cur_vec, sign_vec);
                        b.store_var(val_vec_var, signed_vec);
                    });
                    let final_vec = b.load_var_vec4(val_vec_var);
                    for (lane, &cv) in chunk_vals_vars.iter().enumerate() {
                        let lane_u32 = u32::try_from(lane).unwrap_or(0);
                        let scalar_v = b.composite_extract(b.f32_t, final_vec, lane_u32);
                        b.store_var(cv, scalar_v);
                    }
                });

                let chunk_vals = chunk_vals_vars.map(|cv| b.load_var_f32(cv));
                emit_hadamard1024_from_contiguous_chunk_vals(
                    b, smem, smem_base, lid, elem_base, chunk_vals,
                );
                emit_fused_norm_hadamard_quant_phase(
                    b,
                    smem,
                    smem_base,
                    act_q8_buf,
                    lid,
                    chunk,
                    row,
                    dim,
                    norm,
                    quant,
                    Some(chunk_active),
                );
                if slot + 1 < num_slots {
                    let next_base_off_c = b.const_u32(
                        u32::try_from((slot + 1) * wg_y).unwrap_or(0) * RMS_NORM_VEC4_WG_X,
                    );
                    let has_next_slot = b.u_lt(next_base_off_c, vec_dim);
                    b.emit_if(has_next_slot, |b| {
                        b.workgroup_barrier();
                    });
                }
            });
        }
    });

    b.finish_with_local_size([RMS_NORM_VEC4_WG_X, wg_y_u32, 1])
}

fn emit_hadamard1024_from_contiguous_chunk_vals(
    b: &mut ShaderBuilder,
    smem: u32,
    smem_base: Option<u32>,
    lid: u32,
    elem_base: u32,
    mut chunk_vals: [u32; 4],
) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let start_half = if b.uses_subgroup_shuffle() {
        // Stage half=1 and half=2 inside the 4 contiguous elements per thread.
        let s0 = b.fadd_nc(chunk_vals[0], chunk_vals[1]);
        let d0 = b.fsub_nc(chunk_vals[0], chunk_vals[1]);
        let s1 = b.fadd_nc(chunk_vals[2], chunk_vals[3]);
        let d1 = b.fsub_nc(chunk_vals[2], chunk_vals[3]);
        chunk_vals = [
            b.fadd_nc(s0, s1),
            b.fadd_nc(d0, d1),
            b.fsub_nc(s0, s1),
            b.fsub_nc(d0, d1),
        ];
        // Stages half=4..=128 via wave64 subgroup shuffle (xor_mask 1..=32).
        let c63 = b.const_u32(63);
        let sub_lid = b.uand(lid, c63);
        for xor_mask in [1_u32, 2, 4, 8, 16, 32] {
            let mask_c = b.const_u32(xor_mask);
            let masked = b.uand(sub_lid, mask_c);
            let is_right = b.u_ne(masked, c0);
            for v in &mut chunk_vals {
                let partner = b.subgroup_shuffle_xor(b.f32_t, *v, xor_mask);
                let sum_f = b.fadd_nc(*v, partner);
                let diff_f = b.fsub_nc(partner, *v);
                *v = b.select(b.f32_t, is_right, diff_f, sum_f);
            }
        }
        b.const_u32(256)
    } else {
        c1
    };
    for (lane, &v) in chunk_vals.iter().enumerate() {
        let lane_c = b.const_u32(u32::try_from(lane).unwrap_or(0));
        let local_pos = b.uadd(elem_base, lane_c);
        let smem_pos = smem_base.map_or(local_pos, |sb| b.uadd(sb, local_pos));
        let v_u32 = b.bitcast(b.u32_t, v);
        b.store_wg_u32(smem, smem_pos, v_u32);
    }
    b.workgroup_barrier();
    emit_hadamard1024_smem_stages(b, smem, smem_base, lid, start_half);
}

#[expect(
    clippy::too_many_arguments,
    reason = "Dispatches shared Q8K_4plane or Q8_0 quantization epilogue after 1024-point FWHT."
)]
fn emit_fused_norm_hadamard_quant_phase(
    b: &mut ShaderBuilder,
    smem: u32,
    smem_base: Option<u32>,
    act_q8_buf: u32,
    lid: u32,
    blk1024: u32,
    tok: u32,
    cols: u32,
    norm: u32,
    quant: FusedNormHadamardQuant,
    write_active: Option<u32>,
) {
    match quant {
        FusedNormHadamardQuant::Q8k { pinned } => {
            emit_fused_q8k_quant_phase(
                b,
                smem,
                smem_base,
                act_q8_buf,
                lid,
                blk1024,
                tok,
                cols,
                norm,
                pinned,
                write_active,
            );
        }
        FusedNormHadamardQuant::Q8_0 {
            pinned,
            native_scale,
        } => {
            emit_fused_q8_0_quant_phase(
                b,
                smem,
                smem_base,
                act_q8_buf,
                lid,
                blk1024,
                tok,
                cols,
                norm,
                pinned,
                native_scale,
                write_active,
            );
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Maintains clean single-pass SPIR-V emission for head-level RMSNorm + SiLU gate + grouped-SSM permutation + sign scaling + 1024-point FWHT + quantization."
)]
fn emit_gated_rms_norm_hadamard1024_module(
    quant: FusedNormHadamardQuant,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 8);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let gate_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let sign_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let act_q8_buf = b.storage_buffer(4, ElemType::U32, AccessMode::ReadWrite);
    let smem = b.workgroup_u32_array(1024);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let blk1024 = b.load_input_component(wid_vec, 0);
    let tok = b.load_input_component(wid_vec, 1);

    let cols = b.load_push(push_var, 0);
    let eps_bits = b.load_push(push_var, 1);
    let norm_bits = b.load_push(push_var, 2);
    let has_signs = b.load_push(push_var, 3);
    let use_permute = b.load_push(push_var, 4);
    let num_k_heads = b.load_push(push_var, 5);
    let repetitions = b.load_push(push_var, 6);
    let head_dim = b.load_push(push_var, 7);

    let pinned = match quant {
        FusedNormHadamardQuant::Q8k { pinned } | FusedNormHadamardQuant::Q8_0 { pinned, .. } => {
            pinned
        }
    };

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c4 = b.const_u32(4);
    let c1023 = b.const_u32(1023);
    let c1024 = b.const_u32(1024);
    let f_one = b.const_f32(1.0);
    let eps = b.bitcast(b.f32_t, eps_bits);
    let norm = b.bitcast(b.f32_t, norm_bits);

    let cols_nz = b.u_ne(cols, c0);
    let cols_mod = b.uand(cols, c1023);
    let cols_aligned = b.u_eq(cols_mod, c0);
    let cols_ok = b.logical_and(cols_nz, cols_aligned);

    let hd_ge4 = b.u_ge(head_dim, c4);
    let hd_le1024 = b.u_ge(c1024, head_dim);
    let hd_m1 = b.usub(head_dim, c1);
    let hd_and = b.uand(head_dim, hd_m1);
    let hd_pow2 = b.u_eq(hd_and, c0);
    let hd_ok0 = b.logical_and(hd_ge4, hd_le1024);
    let hd_ok = b.logical_and(hd_ok0, hd_pow2);
    let valid = b.logical_and(cols_ok, hd_ok);

    b.emit_if(valid, |b| {
        let elem_base = b.ushl(lid, c2);
        let blk1024_base = b.umul(blk1024, c1024);
        let dst_pos_base = b.uadd(blk1024_base, elem_base);
        let dst_head = b.udiv(dst_pos_base, head_dim);
        let dst_head_off = b.umul(dst_head, head_dim);
        let d_base = b.usub(dst_pos_base, dst_head_off);

        let perm_flag = b.u_ne(use_permute, c0);
        let rep_nz = b.u_ne(repetitions, c0);
        let kh_nz = b.u_ne(num_k_heads, c0);
        let dims_nz = b.logical_and(rep_nz, kh_nz);
        let permute_active = b.logical_and(perm_flag, dims_nz);
        let src_head_var = b.local_u32_var();
        b.store_var(src_head_var, dst_head);
        b.emit_if(permute_active, |b| {
            let key = b.udiv(dst_head, repetitions);
            let key_rep = b.umul(key, repetitions);
            let repeat = b.usub(dst_head, key_rep);
            let rep_k = b.umul(repeat, num_k_heads);
            let sh = b.uadd(rep_k, key);
            b.store_var(src_head_var, sh);
        });
        let src_head = b.load_var_u32(src_head_var);

        let tok_base = b.umul(tok, cols);
        let src_head_off = b.umul(src_head, head_dim);
        let in_head_base = b.uadd(tok_base, src_head_off);
        let in_base = b.uadd(in_head_base, d_base);

        let mut raw_x = [0_u32; 4];
        let mut sq_arr = [0_u32; 4];
        for lane in 0_u32..4 {
            let lane_c = b.const_u32(lane);
            let idx = b.uadd(in_base, lane_c);
            let x = b.load_sb_f32(in_buf, idx);
            let lane_us = usize::try_from(lane).unwrap_or(0);
            raw_x[lane_us] = x;
            sq_arr[lane_us] = b.fmul_nc(x, x);
        }
        let sq01 = b.fadd_nc(sq_arr[0], sq_arr[1]);
        let sq23 = b.fadd_nc(sq_arr[2], sq_arr[3]);
        let local_sq = b.fadd_nc(sq01, sq23);

        let tph = b.ushr(head_dim, c2);
        let sum_sq = if b.uses_subgroup_shuffle() {
            let mut cur = local_sq;
            for mask in [1_u32, 2, 4, 8, 16, 32] {
                let mask_c = b.const_u32(mask);
                let active_stage = b.u_lt(mask_c, tph);
                let other = b.subgroup_shuffle_xor(b.f32_t, cur, mask);
                let combined = b.fadd_nc(cur, other);
                cur = b.select(b.f32_t, active_stage, combined, cur);
            }
            let c64 = b.const_u32(64);
            let gt_64 = b.u_lt(c64, tph);
            let sum_sq_var = b.local_f32_var();
            b.store_var(sum_sq_var, cur);
            b.emit_if(gt_64, |b| {
                let c6 = b.const_u32(6);
                let c63 = b.const_u32(63);
                let wave_id = b.ushr(lid, c6);
                let sub_lid = b.uand(lid, c63);
                let is_lane0 = b.u_eq(sub_lid, c0);
                b.emit_if(is_lane0, |b| {
                    let cur_u = b.bitcast(b.u32_t, cur);
                    b.store_wg_u32(smem, wave_id, cur_u);
                });
                b.workgroup_barrier();
                let c128 = b.const_u32(128);
                let is_128 = b.u_eq(tph, c128);
                let partner_wave = b.uxor(wave_id, c1);
                let w_self_u = b.load_wg_u32(smem, wave_id);
                let w_pair_u = b.load_wg_u32(smem, partner_wave);
                let w_self = b.bitcast(b.f32_t, w_self_u);
                let w_pair = b.bitcast(b.f32_t, w_pair_u);
                let sum_2 = b.fadd_nc(w_self, w_pair);
                b.emit_if(is_128, |b| {
                    b.store_var(sum_sq_var, sum_2);
                });
                let is_256 = b.u_lt(c128, tph);
                b.emit_if(is_256, |b| {
                    let c3 = b.const_u32(3);
                    let w0_u = b.load_wg_u32(smem, c0);
                    let w1_u = b.load_wg_u32(smem, c1);
                    let w2_u = b.load_wg_u32(smem, c2);
                    let w3_u = b.load_wg_u32(smem, c3);
                    let w0 = b.bitcast(b.f32_t, w0_u);
                    let w1 = b.bitcast(b.f32_t, w1_u);
                    let w2 = b.bitcast(b.f32_t, w2_u);
                    let w3 = b.bitcast(b.f32_t, w3_u);
                    let wave_pair01 = b.fadd_nc(w0, w1);
                    let wave_pair23 = b.fadd_nc(w2, w3);
                    let wave_all = b.fadd_nc(wave_pair01, wave_pair23);
                    b.store_var(sum_sq_var, wave_all);
                });
                b.workgroup_barrier();
            });
            b.load_var_f32(sum_sq_var)
        } else {
            let sq_u = b.bitcast(b.u32_t, local_sq);
            b.store_wg_u32(smem, lid, sq_u);
            b.workgroup_barrier();
            for stride in [1_u32, 2, 4, 8, 16, 32, 64, 128] {
                let sc = b.const_u32(stride);
                let active_stage = b.u_lt(sc, tph);
                b.emit_if(active_stage, |b| {
                    let cur_u = b.load_wg_u32(smem, lid);
                    let oth_idx = b.uxor(lid, sc);
                    let oth_u = b.load_wg_u32(smem, oth_idx);
                    let cur_f = b.bitcast(b.f32_t, cur_u);
                    let oth_f = b.bitcast(b.f32_t, oth_u);
                    let sum_f = b.fadd_nc(cur_f, oth_f);
                    b.workgroup_barrier();
                    let sum_u = b.bitcast(b.u32_t, sum_f);
                    b.store_wg_u32(smem, lid, sum_u);
                    b.workgroup_barrier();
                });
            }
            let total_u = b.load_wg_u32(smem, lid);
            let total = b.bitcast(b.f32_t, total_u);
            b.workgroup_barrier();
            total
        };

        let hd_f = b.u32_to_f32(head_dim);
        let mean = b.fdiv(sum_sq, hd_f);
        let mean_eps = b.fadd_nc(mean, eps);
        let denom = b.f_sqrt(mean_eps);
        let scale = b.fdiv(f_one, denom);

        let signs_active = b.u_ne(has_signs, c0);
        let val_var = b.local_f32_var();
        let mut chunk_vals = [0_u32; 4];
        for lane in 0_u32..4 {
            let lane_c = b.const_u32(lane);
            let lane_us = usize::try_from(lane).unwrap_or(0);
            let local_pos = b.uadd(elem_base, lane_c);
            let d_idx = b.uadd(d_base, lane_c);
            let g_idx = b.uadd(in_base, lane_c);
            let w = b.load_sb_f32(w_buf, d_idx);
            let g = b.load_sb_f32(gate_buf, g_idx);
            let scaled = b.fmul_nc(raw_x[lane_us], scale);
            let normed = b.fmul_nc(scaled, w);
            let gated = emit_silu_mul(b, g, normed, pinned);
            b.store_var(val_var, gated);
            b.emit_if(signs_active, |b| {
                let dst_pos = b.uadd(blk1024_base, local_pos);
                let sign_v = b.load_sb_f32(sign_buf, dst_pos);
                let cur_v = b.load_var_f32(val_var);
                let scaled_v = b.fmul_nc(cur_v, sign_v);
                b.store_var(val_var, scaled_v);
            });
            chunk_vals[lane_us] = b.load_var_f32(val_var);
        }

        emit_hadamard1024_from_contiguous_chunk_vals(b, smem, None, lid, elem_base, chunk_vals);
        emit_fused_norm_hadamard_quant_phase(
            b, smem, None, act_q8_buf, lid, blk1024, tok, cols, norm, quant, None,
        );
    });

    b.finish_with_local_size([HADAMARD_1024_WG_X, 1, 1])
}

/// Emits fused `GatedRMSNorm + [Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8K_4plane` SPIR-V 1.6 words.
///
/// Requires `cols > 0`, `cols % 1024 == 0`, `head_dim >= 4`, `head_dim <= 1024`, and `1024 % head_dim == 0`.
/// Bindings: `0` read-only `input` (`f32`), `1` read-only `norm_weight` (`f32`),
/// `2` read-only `gate` (`f32`), `3` read-only `sign_f32` (`f32`), `4` writable `q8k_4plane` (`u32`).
/// Push constants (`8 × u32`): `[cols, eps_bits, norm_bits, has_signs, use_permute, num_k_heads, repetitions, head_dim]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn gated_rms_norm_hadamard1024_q8k_4plane(pinned: bool) -> Vec<u32> {
    gated_rms_norm_hadamard1024_q8k_4plane_with_subgroup(pinned, false)
}

/// Emits fused `GatedRMSNorm + [Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8K_4plane` with optional wave64 shuffle.
#[must_use]
pub fn gated_rms_norm_hadamard1024_q8k_4plane_with_subgroup(
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_gated_rms_norm_hadamard1024_module(
        FusedNormHadamardQuant::Q8k { pinned },
        use_subgroup_shuffle,
    )
}

/// Emits fused `GatedRMSNorm + [Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8_0` SPIR-V 1.6 words.
///
/// Requires `cols > 0`, `cols % 1024 == 0`, `head_dim >= 4`, `head_dim <= 1024`, and `1024 % head_dim == 0`.
/// Bindings: `0` read-only `input` (`f32`), `1` read-only `norm_weight` (`f32`),
/// `2` read-only `gate` (`f32`), `3` read-only `sign_f32` (`f32`), `4` writable `out_q8` (`u32`).
/// Push constants (`8 × u32`): `[cols, eps_bits, norm_bits, has_signs, use_permute, num_k_heads, repetitions, head_dim]`.
/// Dispatch: `(cols / 1024, tokens, 1)`.
#[must_use]
pub fn gated_rms_norm_hadamard1024_q8_0(pinned: bool, native_scale: bool) -> Vec<u32> {
    gated_rms_norm_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false)
}

/// Emits fused `GatedRMSNorm + [Optional PermuteSSM] + MulSign + Hadamard(1024) + QuantQ8_0` with optional wave64 shuffle.
#[must_use]
pub fn gated_rms_norm_hadamard1024_q8_0_with_subgroup(
    pinned: bool,
    native_scale: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_gated_rms_norm_hadamard1024_module(
        FusedNormHadamardQuant::Q8_0 {
            pinned,
            native_scale,
        },
        use_subgroup_shuffle,
    )
}

/// Emits fused `ADD + RMSNorm + [Optional write norm_out] + MulSign + Hadamard(1024) + QuantQ8K_4plane` SPIR-V 1.6 words (`[256, 2, 1]`).
///
/// Requires `dim > 0`, `dim % 1024 == 0`, and `dim <= MAX_RMS_NORM_VEC4_DIM`.
/// Bindings: `0` read-write `residual_inout` (`vec4`), `1` read-only `delta` (`vec4`),
/// `2` read-only `weight` (`vec4`), `3` read-write `norm_out` (`vec4`),
/// `4` read-only `sign_f32` (`vec4`), `5` read-write `q8k_4plane` (`u32`).
/// Push constants (`5 × u32`): `[dim, eps_bits, norm_bits, has_signs, write_norm]`.
/// Dispatch: `(1, tokens, 1)`.
#[must_use]
pub fn add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_add_rms_norm_hadamard1024_module(
        FusedNormHadamardQuant::Q8k { pinned },
        use_subgroup_shuffle,
        false,
    )
}

/// Emits 512-thread dual-wave `ADD + RMSNorm + MulSign + Hadamard(1024) + QuantQ8K_4plane` (`[256, 2, 1]`).
#[must_use]
pub fn add_rms_norm_hadamard1024_q8k_4plane_512_with_subgroup(
    pinned: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_add_rms_norm_hadamard1024_module(
        FusedNormHadamardQuant::Q8k { pinned },
        use_subgroup_shuffle,
        true,
    )
}

/// Emits fused `ADD + RMSNorm + [Optional write norm_out] + MulSign + Hadamard(1024) + QuantQ8_0` SPIR-V 1.6 words (`[256, 1, 1]`).
///
/// Requires `dim > 0`, `dim % 1024 == 0`, and `dim <= MAX_RMS_NORM_VEC4_DIM`.
/// Bindings: `0` read-write `residual_inout` (`vec4`), `1` read-only `delta` (`vec4`),
/// `2` read-only `weight` (`vec4`), `3` read-write `norm_out` (`vec4`),
/// `4` read-only `sign_f32` (`vec4`), `5` read-write `out_q8` (`u32`).
/// Push constants (`5 × u32`): `[dim, eps_bits, norm_bits, has_signs, write_norm]`.
/// Dispatch: `(1, tokens, 1)`.
#[must_use]
pub fn add_rms_norm_hadamard1024_q8_0_with_subgroup(
    pinned: bool,
    native_scale: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_add_rms_norm_hadamard1024_module(
        FusedNormHadamardQuant::Q8_0 {
            pinned,
            native_scale,
        },
        use_subgroup_shuffle,
        false,
    )
}

/// Emits 512-thread dual-wave `ADD + RMSNorm + MulSign + Hadamard(1024) + QuantQ8_0` (`[256, 2, 1]`).
#[must_use]
pub fn add_rms_norm_hadamard1024_q8_0_512_with_subgroup(
    pinned: bool,
    native_scale: bool,
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_add_rms_norm_hadamard1024_module(
        FusedNormHadamardQuant::Q8_0 {
            pinned,
            native_scale,
        },
        use_subgroup_shuffle,
        true,
    )
}

/// Emits elementwise in-place residual addition SPIR-V 1.6 words (`residual_inout[i] += delta[i]`).
///
/// Bindings: `0` read-write `residual_inout` (`f32`), `1` read-only `delta` (`f32`).
/// Push constants (`1 × u32`): `[len]`. Dispatch: `(len.div_ceil(64), 1, 1)`.
#[must_use]
pub fn residual_add_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let res_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let delta_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let len = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(idx, len);
    b.emit_if(in_bounds, |b| {
        let r = b.load_sb_f32(res_buf, idx);
        let d = b.load_sb_f32(delta_buf, idx);
        let sum = b.fadd_nc(r, d);
        b.store_sb_f32(res_buf, idx, sum);
    });

    b.finish()
}

/// Emits batched 2D in-place residual addition SPIR-V 1.6 words (`[tokens, dim]`).
///
/// Bindings: `0` read-write `residual_inout` (`f32`), `1` read-only `delta` (`f32`).
/// Push constants (`2 × u32`): `[dim, tokens]`. Dispatch: `(dim.div_ceil(64), tokens, 1)`.
#[must_use]
pub fn residual_add_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let res_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let delta_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let col = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let dim = b.load_push(push_var, 0);
    let tokens = b.load_push(push_var, 1);

    let col_ok = b.u_lt(col, dim);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(col_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let base = b.umul(tok, dim);
        let idx = b.uadd(base, col);
        let r = b.load_sb_f32(res_buf, idx);
        let d = b.load_sb_f32(delta_buf, idx);
        let sum = b.fadd_nc(r, d);
        b.store_sb_f32(res_buf, idx, sum);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares NeoX rotary embedding arithmetic cleanly across single-token and batched RoPE kernels."
)]
fn emit_rope_element(
    b: &mut ShaderBuilder,
    vec_buf: u32,
    freqs_buf: u32,
    head_base: u32,
    freq_base: u32,
    d: u32,
    rope_dim: u32,
    round_flag: u32,
) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let half_rope = b.ushr(rope_dim, c1);
    let do_round = b.u_ne(round_flag, c0);
    let is_pair = b.u_lt(d, half_rope);

    b.emit_if_else(
        is_pair,
        |b| {
            let idx0 = b.uadd(head_base, d);
            let idx1 = b.uadd(idx0, half_rope);
            let first = b.load_sb_f32(vec_buf, idx0);
            let second = b.load_sb_f32(vec_buf, idx1);
            let d2 = b.umul(d, c2);
            let f_off = b.uadd(freq_base, d2);
            let f_sin_off = b.uadd(f_off, c1);
            let cos_v = b.load_sb_f32(freqs_buf, f_off);
            let sin_v = b.load_sb_f32(freqs_buf, f_sin_off);

            let fc = b.fmul_nc(first, cos_v);
            let ss = b.fmul_nc(second, sin_v);
            let r0_raw = b.fsub_nc(fc, ss);
            let fs = b.fmul_nc(first, sin_v);
            let sc = b.fmul_nc(second, cos_v);
            let r1_raw = b.fadd_nc(fs, sc);

            b.emit_if_else(
                do_round,
                |b| {
                    let r0 = b.round_f16(r0_raw);
                    let r1 = b.round_f16(r1_raw);
                    b.store_sb_f32(vec_buf, idx0, r0);
                    b.store_sb_f32(vec_buf, idx1, r1);
                },
                |b| {
                    b.store_sb_f32(vec_buf, idx0, r0_raw);
                    b.store_sb_f32(vec_buf, idx1, r1_raw);
                },
            );
        },
        |b| {
            let past_rope = b.u_ge(d, rope_dim);
            let tail_round = b.logical_and(past_rope, do_round);
            b.emit_if(tail_round, |b| {
                let idx = b.uadd(head_base, d);
                let v = b.load_sb_f32(vec_buf, idx);
                let vr = b.round_f16(v);
                b.store_sb_f32(vec_buf, idx, vr);
            });
        },
    );
}

/// Emits per-head NeoX-style rotary embedding (`RoPE`) SPIR-V 1.6 words with optional binary16 rounding.
///
/// Preserves exact Prism `(cos, sin)` pairing across `0..rope_dim/2` paired with `rope_dim/2..rope_dim`,
/// and rounds all `0..head_dim` elements per head to IEEE binary16 when `round_f16 != 0`.
///
/// Bindings: `0` read-write `vec_inout` (`f32`, `[heads, head_dim]`),
/// `1` read-only `freqs` (`f32`, interleaved `[cos0, sin0, ...]`, length `rope_dim`).
/// Push constants (`4 × u32`): `[heads, head_dim, rope_dim, round_f16]`.
/// Dispatch: `(head_dim.div_ceil(64), heads, 1)`.
#[must_use]
pub fn rope_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 4);
    let push_var = push_var.unwrap_or(0);
    let vec_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let freqs_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let d = b.load_input_component(gid, 0);
    let h = b.load_input_component(gid, 1);

    let heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);
    let rope_dim = b.load_push(push_var, 2);
    let round_flag = b.load_push(push_var, 3);

    let d_ok = b.u_lt(d, head_dim);
    let h_ok = b.u_lt(h, heads);
    let in_bounds = b.logical_and(d_ok, h_ok);

    b.emit_if(in_bounds, |b| {
        let c0 = b.const_u32(0);
        let head_base = b.umul(h, head_dim);
        emit_rope_element(
            b, vec_buf, freqs_buf, head_base, c0, d, rope_dim, round_flag,
        );
    });

    b.finish()
}

/// Maximum per-head dimension supported by fused attention head `RMSNorm + RoPE` kernels.
pub const FUSED_HEAD_NORM_ROPE_MAX_DIM: usize = 1024;
const FUSED_HEAD_NORM_ROPE_MAX_DIM_U32: u32 = 1024;

#[expect(
    clippy::too_many_arguments,
    reason = "Shares per-head workgroup RMSNorm into shared memory between fused K and Q attention prep kernels."
)]
fn emit_head_rms_norm_into_smem<F>(
    b: &mut ShaderBuilder,
    w_buf: u32,
    smem: u32,
    wg_reduce: Option<u32>,
    lid: u32,
    head_dim: u32,
    eps_bits: u32,
    mut load_val: F,
) where
    F: FnMut(&mut ShaderBuilder, u32) -> u32,
{
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let eps = b.bitcast(b.f32_t, eps_bits);
    let acc_var = b.local_f32_var();
    b.store_var(acc_var, f_zero);

    b.emit_for_range(lid, head_dim, c64, |b, d| {
        let val = load_val(b, d);
        b.store_wg_f32(smem, d, val);
        let sq = b.fmul_nc(val, val);
        let prev = b.load_var_f32(acc_var);
        let next = b.fadd_nc(prev, sq);
        b.store_var(acc_var, next);
    });

    let partial = b.load_var_f32(acc_var);
    let sum_sq = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

    let dim_f = b.u32_to_f32(head_dim);
    let mean = b.fdiv(sum_sq, dim_f);
    let mean_eps = b.fadd_nc(mean, eps);
    let denom = b.f_sqrt(mean_eps);
    let scale = b.fdiv(f_one, denom);

    b.emit_for_range(lid, head_dim, c64, |b, d| {
        let v = b.load_wg_f32(smem, d);
        let w = b.load_sb_f32(w_buf, d);
        let scaled = b.fmul_nc(v, scale);
        let normed = b.fmul_nc(scaled, w);
        b.store_wg_f32(smem, d, normed);
    });
    b.workgroup_barrier();
}

fn emit_smem_rope_pair(
    b: &mut ShaderBuilder,
    smem: u32,
    freqs_buf: u32,
    freq_base: u32,
    d: u32,
    half_rope: u32,
) -> (u32, u32) {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let second_idx = b.uadd(d, half_rope);
    let first = b.load_wg_f32(smem, d);
    let second = b.load_wg_f32(smem, second_idx);
    let d2 = b.umul(d, c2);
    let f_off = b.uadd(freq_base, d2);
    let f_sin_off = b.uadd(f_off, c1);
    let cos_v = b.load_sb_f32(freqs_buf, f_off);
    let sin_v = b.load_sb_f32(freqs_buf, f_sin_off);

    let fc = b.fmul_nc(first, cos_v);
    let ss = b.fmul_nc(second, sin_v);
    let r0_raw = b.fsub_nc(fc, ss);
    let fs = b.fmul_nc(first, sin_v);
    let sc = b.fmul_nc(second, cos_v);
    let r1_raw = b.fadd_nc(fs, sc);
    (r0_raw, r1_raw)
}

/// Emits fused `RMSNorm + NeoX RoPE(f16) + packed-FP16 KV append` SPIR-V 1.6 words for full-attention K.
///
/// Replaces `rms_norm` + `rope(round_f16=1)` + `kv_append_f16` for `head_dim <= 1024` (even `head_dim`).
/// Bindings: `0` read-only `key_in` (`f32`), `1` read-only `key_norm_w` (`f32`),
/// `2` read-only `rope_freqs` (`f32`), `3` writable `k_cache_u32` (`u32`),
/// `4` read-only `decode_params` (`u32[4]`).
/// Push constants (`7 × u32`): `[kv_heads, head_dim, rope_dim, eps_bits, start_pos, tokens, use_decode_params]`.
/// Dispatch: `(1, kv_heads, tokens)`.
#[must_use]
pub fn rms_norm_rope_kv_append_f16() -> Vec<u32> {
    rms_norm_rope_kv_append_f16_with_subgroup(false)
}

/// Emits fused `RMSNorm + NeoX RoPE(f16) + packed-FP16 KV append` with optional wave64 subgroup shuffle.
#[must_use]
pub fn rms_norm_rope_kv_append_f16_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 7);
    let push_var = push_var.unwrap_or(0);
    let key_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let freqs_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let cache_buf = b.storage_buffer(3, ElemType::U32, AccessMode::ReadWrite);
    let params_buf = b.storage_buffer(4, ElemType::U32, AccessMode::ReadOnly);
    let smem = b.workgroup_f32_array(FUSED_HEAD_NORM_ROPE_MAX_DIM_U32);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let h = b.load_input_component(wid_vec, 1);
    let tok = b.load_input_component(wid_vec, 2);

    let kv_heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);
    let rope_dim = b.load_push(push_var, 2);
    let eps_bits = b.load_push(push_var, 3);
    let push_start_pos = b.load_push(push_var, 4);
    let tokens = b.load_push(push_var, 5);
    let use_decode_params = b.load_push(push_var, 6);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c16 = b.const_u32(16);
    let c64 = b.const_u32(WORKGROUP_X);
    let use_dp = b.u_ne(use_decode_params, c0);
    let dp_pos = b.load_sb_u32(params_buf, c0);
    let start_pos = b.select(b.u32_t, use_dp, dp_pos, push_start_pos);
    let dim_ok = b.u_ne(head_dim, c0);
    let head_ok = b.u_lt(h, kv_heads);
    let tok_ok = b.u_lt(tok, tokens);
    let head_tok_ok = b.logical_and(head_ok, tok_ok);
    let in_bounds = b.logical_and(dim_ok, head_tok_ok);

    b.emit_if(in_bounds, |b| {
        let th = b.umul(tok, kv_heads);
        let row_head = b.uadd(th, h);
        let head_base = b.umul(row_head, head_dim);
        let freq_base = b.umul(tok, rope_dim);

        emit_head_rms_norm_into_smem(
            b,
            w_buf,
            smem,
            wg_reduce,
            lid,
            head_dim,
            eps_bits,
            |b, d| {
                let idx = b.uadd(head_base, d);
                b.load_sb_f32(key_buf, idx)
            },
        );

        let half_rope = b.ushr(rope_dim, c1);
        b.emit_for_range(lid, half_rope, c64, |b, d| {
            let (r0_raw, r1_raw) = emit_smem_rope_pair(b, smem, freqs_buf, freq_base, d, half_rope);
            let second_idx = b.uadd(d, half_rope);
            b.store_wg_f32(smem, d, r0_raw);
            b.store_wg_f32(smem, second_idx, r1_raw);
        });
        b.workgroup_barrier();

        let half_head = b.ushr(head_dim, c1);
        let kv_half_width = b.umul(kv_heads, half_head);
        let dst_pos = b.uadd(start_pos, tok);
        let dst_pos_base = b.umul(dst_pos, kv_half_width);
        let h_half_off = b.umul(h, half_head);
        let cache_head_base = b.uadd(dst_pos_base, h_half_off);

        b.emit_for_range(lid, half_head, c64, |b, p| {
            let e0 = b.ushl(p, c1);
            let e1 = b.uadd(e0, c1);
            let v0 = b.load_wg_f32(smem, e0);
            let v1 = b.load_wg_f32(smem, e1);
            let h0 = b.round_f16_bits(v0);
            let h1 = b.round_f16_bits(v1);
            let hi_shifted = b.ushl(h1, c16);
            let packed = b.uor(h0, hi_shifted);
            let dst = b.uadd(cache_head_base, p);
            b.store_sb_u32(cache_buf, dst, packed);
        });
    });

    b.finish()
}

/// Emits fused `DeinterleaveQGate + RMSNorm + NeoX RoPE` SPIR-V 1.6 words for full-attention Q.
///
/// Replaces `deinterleave_q_gate` + `rms_norm` + `rope` for `head_dim <= 1024`.
/// Bindings: `0` read-only `q_gate_in` (`f32`), `1` read-only `q_norm_w` (`f32`),
/// `2` read-only `rope_freqs` (`f32`), `3` writable `q_out` (`f32`), `4` writable `gate_out` (`f32`).
/// Push constants (`6 × u32`): `[num_heads, head_dim, rope_dim, eps_bits, round_f16, tokens]`.
/// Dispatch: `(1, num_heads, tokens)`.
#[must_use]
pub fn deinterleave_q_gate_rms_norm_rope() -> Vec<u32> {
    deinterleave_q_gate_rms_norm_rope_with_subgroup(false)
}

/// Emits fused `DeinterleaveQGate + RMSNorm + NeoX RoPE` with optional wave64 subgroup shuffle.
#[must_use]
pub fn deinterleave_q_gate_rms_norm_rope_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 6);
    let push_var = push_var.unwrap_or(0);
    let q_gate_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let w_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let freqs_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let q_out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);
    let gate_out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);
    let smem = b.workgroup_f32_array(FUSED_HEAD_NORM_ROPE_MAX_DIM_U32);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let h = b.load_input_component(wid_vec, 1);
    let tok = b.load_input_component(wid_vec, 2);

    let num_heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);
    let rope_dim = b.load_push(push_var, 2);
    let eps_bits = b.load_push(push_var, 3);
    let round_flag = b.load_push(push_var, 4);
    let tokens = b.load_push(push_var, 5);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c64 = b.const_u32(WORKGROUP_X);
    let dim_ok = b.u_ne(head_dim, c0);
    let head_ok = b.u_lt(h, num_heads);
    let tok_ok = b.u_lt(tok, tokens);
    let head_tok_ok = b.logical_and(head_ok, tok_ok);
    let in_bounds = b.logical_and(dim_ok, head_tok_ok);

    b.emit_if(in_bounds, |b| {
        let th = b.umul(tok, num_heads);
        let row_head = b.uadd(th, h);
        let dst_base = b.umul(row_head, head_dim);
        let two_dim = b.umul(c2, head_dim);
        let q_head_base = b.umul(row_head, two_dim);
        let g_head_base = b.uadd(q_head_base, head_dim);
        let freq_base = b.umul(tok, rope_dim);

        emit_head_rms_norm_into_smem(
            b,
            w_buf,
            smem,
            wg_reduce,
            lid,
            head_dim,
            eps_bits,
            |b, d| {
                let q_src = b.uadd(q_head_base, d);
                let g_src = b.uadd(g_head_base, d);
                let dst_idx = b.uadd(dst_base, d);
                let q_val = b.load_sb_f32(q_gate_buf, q_src);
                let g_val = b.load_sb_f32(q_gate_buf, g_src);
                b.store_sb_f32(gate_out_buf, dst_idx, g_val);
                q_val
            },
        );

        let half_rope = b.ushr(rope_dim, c1);
        let do_round = b.u_ne(round_flag, c0);
        let store_opt_f16 = |b: &mut ShaderBuilder, dst: u32, raw: u32| {
            b.emit_if_else(
                do_round,
                |b| {
                    let r = b.round_f16(raw);
                    b.store_sb_f32(q_out_buf, dst, r);
                },
                |b| b.store_sb_f32(q_out_buf, dst, raw),
            );
        };
        b.emit_for_range(lid, head_dim, c64, |b, d| {
            let is_pair = b.u_lt(d, half_rope);
            b.emit_if_else(
                is_pair,
                |b| {
                    let (r0_raw, r1_raw) =
                        emit_smem_rope_pair(b, smem, freqs_buf, freq_base, d, half_rope);
                    let dst0 = b.uadd(dst_base, d);
                    let dst1 = b.uadd(dst0, half_rope);
                    store_opt_f16(b, dst0, r0_raw);
                    store_opt_f16(b, dst1, r1_raw);
                },
                |b| {
                    let past_rope = b.u_ge(d, rope_dim);
                    b.emit_if(past_rope, |b| {
                        let v = b.load_wg_f32(smem, d);
                        let dst = b.uadd(dst_base, d);
                        store_opt_f16(b, dst, v);
                    });
                },
            );
        });
    });

    b.finish()
}

/// Emits batched multi-token NeoX-style rotary embedding (`RoPE`) SPIR-V 1.6 words.
///
/// Bindings: `0` read-write `vec_inout` (`f32`, `[tokens, heads, head_dim]`),
/// `1` read-only `freqs` (`f32`, `[tokens, rope_dim]`).
/// Push constants (`5 × u32`): `[heads, head_dim, rope_dim, round_f16, tokens]`.
/// Dispatch: `(head_dim.div_ceil(64), heads, tokens)`.
#[must_use]
pub fn rope_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 5);
    let push_var = push_var.unwrap_or(0);
    let vec_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let freqs_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let d = b.load_input_component(gid, 0);
    let h = b.load_input_component(gid, 1);
    let tok = b.load_input_component(gid, 2);

    let heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);
    let rope_dim = b.load_push(push_var, 2);
    let round_flag = b.load_push(push_var, 3);
    let tokens = b.load_push(push_var, 4);

    let d_ok = b.u_lt(d, head_dim);
    let h_ok = b.u_lt(h, heads);
    let tok_ok = b.u_lt(tok, tokens);
    let head_elem_ok = b.logical_and(d_ok, h_ok);
    let in_bounds = b.logical_and(head_elem_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let th = b.umul(tok, heads);
        let row_head = b.uadd(th, h);
        let head_base = b.umul(row_head, head_dim);
        let freq_base = b.umul(tok, rope_dim);
        emit_rope_element(
            b, vec_buf, freqs_buf, head_base, freq_base, d, rope_dim, round_flag,
        );
    });

    b.finish()
}

/// Emits elementwise attention output gating SPIR-V 1.6 words (`values_inout[i] *= sigmoid(gate[i])`).
///
/// Bindings: `0` read-write `values_inout` (`f32`), `1` read-only `gate` (`f32`).
/// Push constants (`1 × u32`): `[len]`. Dispatch: `(len.div_ceil(64), 1, 1)`.
#[must_use]
pub fn mul_sigmoid_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let vals_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let gate_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let len = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(idx, len);
    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let f_one = b.const_f32(1.0);
        let v = b.load_sb_f32(vals_buf, idx);
        let g = b.load_sb_f32(gate_buf, idx);
        let neg_g = b.fsub_nc(f_zero, g);
        let e = b.f_exp(neg_g);
        let denom = b.fadd_nc(f_one, e);
        let sig = b.fdiv(f_one, denom);
        let out = b.fmul_nc(v, sig);
        b.store_sb_f32(vals_buf, idx, out);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares causal conv1d + rolling history shift + SiLU across offset=0 and token-indexed variants."
)]
fn emit_conv1d_silu_body(
    b: &mut ShaderBuilder,
    qkv_buf: u32,
    state_buf: u32,
    weight_buf: u32,
    out_buf: u32,
    ch: u32,
    qkv_offset: u32,
    channels: u32,
    kernel_size: u32,
) {
    let ch_ok = b.u_lt(ch, channels);
    let c0 = b.const_u32(0);
    let k_ok = b.u_ne(kernel_size, c0);
    let in_bounds = b.logical_and(ch_ok, k_ok);

    b.emit_if(in_bounds, |b| {
        let c1 = b.const_u32(1);
        let f_zero = b.const_f32(0.0);
        let f_one = b.const_f32(1.0);

        let hist_width = b.usub(kernel_size, c1);
        let w_base = b.umul(ch, kernel_size);
        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);

        let has_hist = b.u_lt(c1, kernel_size);
        b.emit_if(has_hist, |b| {
            let h_base = b.umul(ch, hist_width);
            b.emit_for_range(c0, hist_width, c1, |b, t| {
                let h_idx = b.uadd(h_base, t);
                let w_idx = b.uadd(w_base, t);
                let hv = b.load_sb_f32(state_buf, h_idx);
                let wv = b.load_sb_f32(weight_buf, w_idx);
                let prod = b.fmul_nc(hv, wv);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, prod);
                b.store_var(acc_var, next);
            });
        });

        let qkv_idx = b.uadd(qkv_offset, ch);
        let cur = b.load_sb_f32(qkv_buf, qkv_idx);
        let w_cur_idx = b.uadd(w_base, hist_width);
        let w_cur = b.load_sb_f32(weight_buf, w_cur_idx);
        let cur_prod = b.fmul_nc(cur, w_cur);
        let prev_sum = b.load_var_f32(acc_var);
        let conv_val = b.fadd_nc(prev_sum, cur_prod);

        b.emit_if(has_hist, |b| {
            let h_base = b.umul(ch, hist_width);
            let shift_limit = b.usub(hist_width, c1);
            b.emit_for_range(c0, shift_limit, c1, |b, t| {
                let dst_idx = b.uadd(h_base, t);
                let src_idx = b.uadd(dst_idx, c1);
                let next_h = b.load_sb_f32(state_buf, src_idx);
                b.store_sb_f32(state_buf, dst_idx, next_h);
            });
            let last_idx = b.uadd(h_base, shift_limit);
            b.store_sb_f32(state_buf, last_idx, cur);
        });

        let neg_val = b.fsub_nc(f_zero, conv_val);
        let e = b.f_exp(neg_val);
        let denom = b.fadd_nc(f_one, e);
        let activated = b.fdiv(conv_val, denom);
        b.store_sb_f32(out_buf, ch, activated);
    });
}

/// Emits depthwise causal `conv1d` + rolling history shift + `SiLU` SPIR-V 1.6 words.
///
/// Matches Prism's channel-major `conv_state` layout (`channels * (kernel_size - 1)` floats, oldest
/// tap first) and channel-major `conv_weight` (`channels * kernel_size` floats).
///
/// Bindings: `0` read-only `qkv_in` (`f32`), `1` read-write `conv_state_inout` (`f32`),
/// `2` read-only `conv_weight` (`f32`), `3` writable `conv_out` (`f32`).
/// Push constants (`2 × u32`): `[channels, kernel_size]`. Dispatch: `(channels.div_ceil(64), 1, 1)`.
#[must_use]
pub fn conv1d_silu_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let ch = b.load_input_component(gid, 0);
    let channels = b.load_push(push_var, 0);
    let kernel_size = b.load_push(push_var, 1);
    let c0 = b.const_u32(0);

    emit_conv1d_silu_body(
        &mut b,
        qkv_buf,
        state_buf,
        weight_buf,
        out_buf,
        ch,
        c0,
        channels,
        kernel_size,
    );

    b.finish()
}

/// Emits offset-indexed depthwise causal `conv1d` + rolling history shift + `SiLU` SPIR-V 1.6 words.
///
/// Reads `qkv_in[qkv_offset + ch]` and writes `conv_out[ch]` (`0..channels`) so batched token
/// loops avoid unaligned storage buffer subspans.
///
/// Bindings: `0` read-only `qkv_in` (`f32`), `1` read-write `conv_state_inout` (`f32`),
/// `2` read-only `conv_weight` (`f32`), `3` writable `conv_out` (`f32`).
/// Push constants (`3 × u32`): `[channels, kernel_size, qkv_offset]`.
/// Dispatch: `(channels.div_ceil(64), 1, 1)`.
#[must_use]
pub fn conv1d_silu_offset_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let ch = b.load_input_component(gid, 0);
    let channels = b.load_push(push_var, 0);
    let kernel_size = b.load_push(push_var, 1);
    let qkv_offset = b.load_push(push_var, 2);

    emit_conv1d_silu_body(
        &mut b,
        qkv_buf,
        state_buf,
        weight_buf,
        out_buf,
        ch,
        qkv_offset,
        channels,
        kernel_size,
    );

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Encapsulates one in-place conv1d + register shift + SiLU step inside batched token scan."
)]
fn emit_conv1d_silu_batched_step(
    b: &mut ShaderBuilder,
    qkv_buf: u32,
    qkv_idx: u32,
    hist_width: u32,
    has_hist: u32,
    w_cur: u32,
    h_vars: [u32; 7],
    w_vars: [u32; 7],
    acc_var: u32,
) {
    let c1 = b.const_u32(1);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);

    let cur = b.load_sb_f32(qkv_buf, qkv_idx);
    b.store_var(acc_var, f_zero);

    b.emit_if(has_hist, |b| {
        for tap in 0_u32..7 {
            let tap_c = b.const_u32(tap);
            let tap_ok = b.u_lt(tap_c, hist_width);
            b.emit_if(tap_ok, |b| {
                let tap_i = usize::try_from(tap).unwrap_or(0);
                let hv = b.load_var_f32(h_vars[tap_i]);
                let wv = b.load_var_f32(w_vars[tap_i]);
                let prod = b.fmul_nc(hv, wv);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, prod);
                b.store_var(acc_var, next);
            });
        }
    });

    let cur_prod = b.fmul_nc(cur, w_cur);
    let prev_sum = b.load_var_f32(acc_var);
    let conv_val = b.fadd_nc(prev_sum, cur_prod);

    b.emit_if(has_hist, |b| {
        let last_tap = b.usub(hist_width, c1);
        for tap in 0_u32..7 {
            let tap_c = b.const_u32(tap);
            let tap_i = usize::try_from(tap).unwrap_or(0);
            if tap < 6 {
                let shift_ok = b.u_lt(tap_c, last_tap);
                b.emit_if(shift_ok, |b| {
                    let next_hv = b.load_var_f32(h_vars[tap_i + 1]);
                    b.store_var(h_vars[tap_i], next_hv);
                });
            }
            let is_last = b.u_eq(tap_c, last_tap);
            b.emit_if(is_last, |b| {
                b.store_var(h_vars[tap_i], cur);
            });
        }
    });

    let neg_val = b.fsub_nc(f_zero, conv_val);
    let e = b.f_exp(neg_val);
    let denom = b.fadd_nc(f_one, e);
    let activated = b.fdiv(conv_val, denom);
    b.store_sb_f32(qkv_buf, qkv_idx, activated);
}

/// Emits single-dispatch register-resident batched causal `conv1d` + `SiLU` in-place SPIR-V 1.6 words.
///
/// Supports `kernel_size <= 8` (`kernel_size - 1 <= 7` history taps held in function-scoped registers
/// across `0..tokens`), reading initial `conv_state` once before the loop and writing the final
/// `conv_state` once after the loop while transforming `qkv_inout[t * channels + ch]` in-place.
///
/// Bindings: `0` read-write `qkv_inout` (`f32`), `1` read-write `conv_state_inout` (`f32`),
/// `2` read-only `conv_weight` (`f32`).
/// Push constants (`3 × u32`): `[channels, kernel_size, tokens]`.
/// Dispatch: `(channels.div_ceil(64), 1, 1)`.
#[must_use]
pub fn conv1d_silu_batched_inplace_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let ch = b.load_input_component(gid, 0);
    let channels = b.load_push(push_var, 0);
    let kernel_size = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c8 = b.const_u32(8);
    let ch_ok = b.u_lt(ch, channels);
    let k_nonzero = b.u_ne(kernel_size, c0);
    let k_bounded = b.u_ge(c8, kernel_size);
    let k_ok = b.logical_and(k_nonzero, k_bounded);
    let in_bounds = b.logical_and(ch_ok, k_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let h_vars: [u32; 7] = std::array::from_fn(|_| b.local_f32_var());
        let w_vars: [u32; 7] = std::array::from_fn(|_| b.local_f32_var());
        let acc_var = b.local_f32_var();
        for &v in h_vars.iter().chain(&w_vars) {
            b.store_var(v, f_zero);
        }
        b.store_var(acc_var, f_zero);

        let hist_width = b.usub(kernel_size, c1);
        let w_base = b.umul(ch, kernel_size);
        let w_cur_idx = b.uadd(w_base, hist_width);
        let w_cur = b.load_sb_f32(weight_buf, w_cur_idx);
        let has_hist = b.u_lt(c1, kernel_size);

        b.emit_if(has_hist, |b| {
            let h_base = b.umul(ch, hist_width);
            for tap in 0_u32..7 {
                let tap_c = b.const_u32(tap);
                let tap_ok = b.u_lt(tap_c, hist_width);
                b.emit_if(tap_ok, |b| {
                    let h_idx = b.uadd(h_base, tap_c);
                    let w_idx = b.uadd(w_base, tap_c);
                    let hv = b.load_sb_f32(state_buf, h_idx);
                    let wv = b.load_sb_f32(weight_buf, w_idx);
                    let tap_i = usize::try_from(tap).unwrap_or(0);
                    b.store_var(h_vars[tap_i], hv);
                    b.store_var(w_vars[tap_i], wv);
                });
            }
        });

        b.emit_for_range(c0, tokens, c1, |b, tok| {
            let tok_off = b.umul(tok, channels);
            let qkv_idx = b.uadd(tok_off, ch);
            emit_conv1d_silu_batched_step(
                b, qkv_buf, qkv_idx, hist_width, has_hist, w_cur, h_vars, w_vars, acc_var,
            );
        });

        b.emit_if(has_hist, |b| {
            let h_base = b.umul(ch, hist_width);
            for tap in 0_u32..7 {
                let tap_c = b.const_u32(tap);
                let tap_ok = b.u_lt(tap_c, hist_width);
                b.emit_if(tap_ok, |b| {
                    let tap_i = usize::try_from(tap).unwrap_or(0);
                    let hv = b.load_var_f32(h_vars[tap_i]);
                    let h_idx = b.uadd(h_base, tap_c);
                    b.store_sb_f32(state_buf, h_idx, hv);
                });
            }
        });
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tap-major single-token conv1d + history shift + SiLU body shared between zero-offset and offset entry points."
)]
fn emit_conv1d_silu_tap_major_body(
    b: &mut ShaderBuilder,
    qkv_buf: u32,
    state_buf: u32,
    weight_buf: u32,
    out_buf: u32,
    ch: u32,
    qkv_offset: u32,
    channels: u32,
    kernel_size: u32,
) {
    let ch_ok = b.u_lt(ch, channels);
    let c0 = b.const_u32(0);
    let k_ok = b.u_ne(kernel_size, c0);
    let in_bounds = b.logical_and(ch_ok, k_ok);

    b.emit_if(in_bounds, |b| {
        let c1 = b.const_u32(1);
        let f_zero = b.const_f32(0.0);
        let f_one = b.const_f32(1.0);

        let hist_width = b.usub(kernel_size, c1);
        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);

        let has_hist = b.u_lt(c1, kernel_size);
        b.emit_if(has_hist, |b| {
            b.emit_for_range(c0, hist_width, c1, |b, t| {
                let tap_off = b.umul(t, channels);
                let idx = b.uadd(tap_off, ch);
                let hv = b.load_sb_f32(state_buf, idx);
                let wv = b.load_sb_f32(weight_buf, idx);
                let prod = b.fmul_nc(hv, wv);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, prod);
                b.store_var(acc_var, next);
            });
        });

        let qkv_idx = b.uadd(qkv_offset, ch);
        let cur = b.load_sb_f32(qkv_buf, qkv_idx);
        let cur_tap_off = b.umul(hist_width, channels);
        let w_cur_idx = b.uadd(cur_tap_off, ch);
        let w_cur = b.load_sb_f32(weight_buf, w_cur_idx);
        let cur_prod = b.fmul_nc(cur, w_cur);
        let prev_sum = b.load_var_f32(acc_var);
        let conv_val = b.fadd_nc(prev_sum, cur_prod);

        b.emit_if(has_hist, |b| {
            let shift_limit = b.usub(hist_width, c1);
            b.emit_for_range(c0, shift_limit, c1, |b, t| {
                let dst_off = b.umul(t, channels);
                let dst_idx = b.uadd(dst_off, ch);
                let src_idx = b.uadd(dst_idx, channels);
                let next_h = b.load_sb_f32(state_buf, src_idx);
                b.store_sb_f32(state_buf, dst_idx, next_h);
            });
            let last_off = b.umul(shift_limit, channels);
            let last_idx = b.uadd(last_off, ch);
            b.store_sb_f32(state_buf, last_idx, cur);
        });

        let neg_val = b.fsub_nc(f_zero, conv_val);
        let e = b.f_exp(neg_val);
        let denom = b.fadd_nc(f_one, e);
        let activated = b.fdiv(conv_val, denom);
        b.store_sb_f32(out_buf, ch, activated);
    });
}

/// Emits tap-major depthwise causal `conv1d` + rolling shift + `SiLU` (`state[3, C]`, `weight[K, C]`).
#[must_use]
pub fn conv1d_silu_tap_major_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let ch = b.load_input_component(gid, 0);
    let channels = b.load_push(push_var, 0);
    let kernel_size = b.load_push(push_var, 1);
    let c0 = b.const_u32(0);

    emit_conv1d_silu_tap_major_body(
        &mut b,
        qkv_buf,
        state_buf,
        weight_buf,
        out_buf,
        ch,
        c0,
        channels,
        kernel_size,
    );

    b.finish()
}

/// Emits tap-major offset-indexed depthwise causal `conv1d` + rolling shift + `SiLU`.
#[must_use]
pub fn conv1d_silu_offset_tap_major_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let ch = b.load_input_component(gid, 0);
    let channels = b.load_push(push_var, 0);
    let kernel_size = b.load_push(push_var, 1);
    let qkv_offset = b.load_push(push_var, 2);

    emit_conv1d_silu_tap_major_body(
        &mut b,
        qkv_buf,
        state_buf,
        weight_buf,
        out_buf,
        ch,
        qkv_offset,
        channels,
        kernel_size,
    );

    b.finish()
}

/// Emits tap-major single-dispatch batched causal `conv1d` + `SiLU` in-place (`kernel_size <= 8`).
#[must_use]
pub fn conv1d_silu_batched_inplace_tap_major_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let ch = b.load_input_component(gid, 0);
    let channels = b.load_push(push_var, 0);
    let kernel_size = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c8 = b.const_u32(8);
    let ch_ok = b.u_lt(ch, channels);
    let k_nonzero = b.u_ne(kernel_size, c0);
    let k_bounded = b.u_ge(c8, kernel_size);
    let k_ok = b.logical_and(k_nonzero, k_bounded);
    let in_bounds = b.logical_and(ch_ok, k_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let h_vars: [u32; 7] = std::array::from_fn(|_| b.local_f32_var());
        let w_vars: [u32; 7] = std::array::from_fn(|_| b.local_f32_var());
        let acc_var = b.local_f32_var();
        for &v in h_vars.iter().chain(&w_vars) {
            b.store_var(v, f_zero);
        }
        b.store_var(acc_var, f_zero);

        let hist_width = b.usub(kernel_size, c1);
        let cur_tap_off = b.umul(hist_width, channels);
        let w_cur_idx = b.uadd(cur_tap_off, ch);
        let w_cur = b.load_sb_f32(weight_buf, w_cur_idx);
        let has_hist = b.u_lt(c1, kernel_size);

        b.emit_if(has_hist, |b| {
            for tap in 0_u32..7 {
                let tap_c = b.const_u32(tap);
                let tap_ok = b.u_lt(tap_c, hist_width);
                b.emit_if(tap_ok, |b| {
                    let tap_off = b.umul(tap_c, channels);
                    let idx = b.uadd(tap_off, ch);
                    let hv = b.load_sb_f32(state_buf, idx);
                    let wv = b.load_sb_f32(weight_buf, idx);
                    let tap_i = usize::try_from(tap).unwrap_or(0);
                    b.store_var(h_vars[tap_i], hv);
                    b.store_var(w_vars[tap_i], wv);
                });
            }
        });

        b.emit_for_range(c0, tokens, c1, |b, tok| {
            let tok_off = b.umul(tok, channels);
            let qkv_idx = b.uadd(tok_off, ch);
            emit_conv1d_silu_batched_step(
                b, qkv_buf, qkv_idx, hist_width, has_hist, w_cur, h_vars, w_vars, acc_var,
            );
        });

        b.emit_if(has_hist, |b| {
            for tap in 0_u32..7 {
                let tap_c = b.const_u32(tap);
                let tap_ok = b.u_lt(tap_c, hist_width);
                b.emit_if(tap_ok, |b| {
                    let tap_i = usize::try_from(tap).unwrap_or(0);
                    let hv = b.load_var_f32(h_vars[tap_i]);
                    let tap_off = b.umul(tap_c, channels);
                    let h_idx = b.uadd(tap_off, ch);
                    b.store_sb_f32(state_buf, h_idx, hv);
                });
            }
        });
    });

    b.finish()
}

struct TapMajorK4Channel {
    ch: u32,
    ch_p1: u32,
    ch_p2: u32,
    state_vars: [u32; 3],
    weights: [u32; 4],
}

fn load_tap_major_k4_channel(
    b: &mut ShaderBuilder,
    state_buf: u32,
    weight_buf: u32,
    ch: u32,
    channels: u32,
) -> TapMajorK4Channel {
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let ch_p1 = b.uadd(ch, channels);
    let c2_ch = b.umul(c2, channels);
    let ch_p2 = b.uadd(ch, c2_ch);
    let c3_ch = b.umul(c3, channels);
    let ch_p3 = b.uadd(ch, c3_ch);

    let state_vars = [b.local_f32_var(), b.local_f32_var(), b.local_f32_var()];
    for (&var, idx) in state_vars.iter().zip([ch, ch_p1, ch_p2]) {
        let init = b.load_sb_f32(state_buf, idx);
        b.store_var(var, init);
    }

    let weights = [
        b.load_sb_f32(weight_buf, ch),
        b.load_sb_f32(weight_buf, ch_p1),
        b.load_sb_f32(weight_buf, ch_p2),
        b.load_sb_f32(weight_buf, ch_p3),
    ];

    TapMajorK4Channel {
        ch,
        ch_p1,
        ch_p2,
        state_vars,
        weights,
    }
}

fn emit_conv1d_k4_step_silu(
    b: &mut ShaderBuilder,
    chan: &TapMajorK4Channel,
    cur: u32,
    f_zero: u32,
    f_one: u32,
) -> u32 {
    let h0 = b.load_var_f32(chan.state_vars[0]);
    let h1 = b.load_var_f32(chan.state_vars[1]);
    let h2 = b.load_var_f32(chan.state_vars[2]);

    let p0 = b.fmul_nc(h0, chan.weights[0]);
    let s0 = b.fadd_nc(f_zero, p0);
    let p1 = b.fmul_nc(h1, chan.weights[1]);
    let s1 = b.fadd_nc(s0, p1);
    let p2 = b.fmul_nc(h2, chan.weights[2]);
    let s2 = b.fadd_nc(s1, p2);
    let p3 = b.fmul_nc(cur, chan.weights[3]);
    let conv_val = b.fadd_nc(s2, p3);

    b.store_var(chan.state_vars[0], h1);
    b.store_var(chan.state_vars[1], h2);
    b.store_var(chan.state_vars[2], cur);

    let neg_val = b.fsub_nc(f_zero, conv_val);
    let e = b.f_exp(neg_val);
    let denom = b.fadd_nc(f_one, e);
    b.fdiv(conv_val, denom)
}

fn store_tap_major_k4_channel_state(
    b: &mut ShaderBuilder,
    state_buf: u32,
    chan: &TapMajorK4Channel,
) {
    for (&var, idx) in chan
        .state_vars
        .iter()
        .zip([chan.ch, chan.ch_p1, chan.ch_p2])
    {
        let val = b.load_var_f32(var);
        b.store_sb_f32(state_buf, idx, val);
    }
}

/// Emits specialized unrolled `kernel_size == 4` tap-major batched causal `conv1d` + `SiLU` in-place.
///
/// Coalesces `[3, C]` state and `[4, C]` weight reads/writes across `ch = gid.x` with zero tap
/// loops or branches, maintaining exact `0 ULP` reduction order `(((0 + h0*w0) + h1*w1) + h2*w2) + cur*w3`.
///
/// Bindings: `0` read-write `qkv_inout` (`f32`), `1` read-write `conv_state_inout` (`f32`, `[3, C]`),
/// `2` read-only `conv_weight` (`f32`, `[4, C]`).
/// Push constants (`2 × u32`): `[channels, tokens]`. Dispatch: `(channels.div_ceil(64), 1, 1)`.
#[must_use]
pub fn conv1d_silu_batched_inplace_tap_major_k4_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let ch = b.load_input_component(gid, 0);
    let channels = b.load_push(push_var, 0);
    let tokens = b.load_push(push_var, 1);

    let in_bounds = b.u_lt(ch, channels);
    b.emit_if(in_bounds, |b| {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let f_zero = b.const_f32(0.0);
        let f_one = b.const_f32(1.0);

        let chan = load_tap_major_k4_channel(b, state_buf, weight_buf, ch, channels);

        b.emit_for_range(c0, tokens, c1, |b, tok| {
            let tok_off = b.umul(tok, channels);
            let qkv_idx = b.uadd(tok_off, ch);
            let cur = b.load_sb_f32(qkv_buf, qkv_idx);
            let activated = emit_conv1d_k4_step_silu(b, &chan, cur, f_zero, f_one);
            b.store_sb_f32(qkv_buf, qkv_idx, activated);
        });

        store_tap_major_k4_channel_state(b, state_buf, &chan);
    });

    b.finish()
}

/// Emits fused tap-major `k = 4` `Conv1D + SiLU + ClampedL2(head_dim = 128)` SPIR-V 1.6 words.
///
/// Each `[64, 1, 1]` workgroup owns one 128-channel head (`ch0 = wid.x * 128 + lid`, `ch1 = ch0 + 64`),
/// updates `[3, C]` `conv_state` with raw pre-activation values in registers across `tok in 0..tokens`,
/// L2-normalizes Q/K heads (`wid.x < qk_heads`), and writes V heads directly.
///
/// Bindings: `0` read-write `qkv_inout` (`f32`), `1` read-write `conv_state_inout` (`f32`, `[3, C]`),
/// `2` read-only `conv_weight` (`f32`, `[4, C]`).
/// Push constants (`4 × u32`): `[channels, tokens, qk_heads, eps_bits]`.
/// Dispatch: `(channels / 128, 1, 1)`.
#[must_use]
pub fn conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32() -> Vec<u32> {
    conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(false)
}

/// Emits fused tap-major `k = 4` `Conv1D + SiLU + ClampedL2(head_dim = 128)` SPIR-V 1.6 words
/// with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_conv1d_silu_l2_norm_k4_d128(use_subgroup_shuffle, false)
}

/// Emits the fused Conv1D/SiLU/L2 kernel with GDN gate preparation in its value-head epilogue.
///
/// The first three bindings and push constants match the baseline Conv1D/SiLU/L2 kernel.
/// Extra bindings are `3` read-write alpha, `4` read-write beta, `5` read-only time bias
/// and `6` read-only SSM A. Gates are token-major with one entry per value head.
#[must_use]
pub fn conv1d_silu_l2_norm_gdn_gates_k4_d128_f32(use_subgroup_shuffle: bool) -> Vec<u32> {
    emit_conv1d_silu_l2_norm_k4_d128(use_subgroup_shuffle, true)
}

fn emit_conv1d_silu_l2_norm_k4_d128(use_subgroup_shuffle: bool, fuse_gdn_gates: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let qkv_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let state_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let weight_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let gates = fuse_gdn_gates.then(|| {
        [
            b.storage_buffer(3, ElemType::F32, AccessMode::ReadWrite),
            b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite),
            b.storage_buffer(5, ElemType::F32, AccessMode::ReadOnly),
            b.storage_buffer(6, ElemType::F32, AccessMode::ReadOnly),
        ]
    });
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let head_idx = b.load_input_component(wid_vec, 0);

    let channels = b.load_push(push_var, 0);
    let tokens = b.load_push(push_var, 1);
    let qk_heads = b.load_push(push_var, 2);
    let eps_bits = b.load_push(push_var, 3);
    let eps = b.bitcast(b.f32_t, eps_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c7 = b.const_u32(7);
    let c64 = b.const_u32(WORKGROUP_X);
    let c127 = b.const_u32(127);

    let ch_mod128 = b.uand(channels, c127);
    let aligned = b.u_eq(ch_mod128, c0);
    let num_heads = b.ushr(channels, c7);
    let head_ok = b.u_lt(head_idx, num_heads);
    let in_bounds = b.logical_and(aligned, head_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let f_one = b.const_f32(1.0);
        let head_base = b.ushl(head_idx, c7);
        let ch0 = b.uadd(head_base, lid);
        let ch1 = b.uadd(ch0, c64);
        let is_qk = b.u_lt(head_idx, qk_heads);

        let chan0 = load_tap_major_k4_channel(b, state_buf, weight_buf, ch0, channels);
        let chan1 = load_tap_major_k4_channel(b, state_buf, weight_buf, ch1, channels);

        b.emit_for_range(c0, tokens, c1, |b, tok| {
            let tok_off = b.umul(tok, channels);
            let idx0 = b.uadd(tok_off, ch0);
            let idx1 = b.uadd(tok_off, ch1);
            let cur0 = b.load_sb_f32(qkv_buf, idx0);
            let cur1 = b.load_sb_f32(qkv_buf, idx1);

            let act0 = emit_conv1d_k4_step_silu(b, &chan0, cur0, f_zero, f_one);
            let act1 = emit_conv1d_k4_step_silu(b, &chan1, cur1, f_zero, f_one);

            b.emit_if_else(
                is_qk,
                |b| {
                    let sq0 = b.fmul_nc(act0, act0);
                    let sq1 = b.fmul_nc(act1, act1);
                    let partial = b.fadd_nc(sq0, sq1);
                    let sum_sq = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);
                    let norm = b.f_sqrt(sum_sq);
                    let clamped = b.f_max(norm, eps);
                    let scale = b.fdiv(f_one, clamped);
                    let out0 = b.fmul_nc(act0, scale);
                    let out1 = b.fmul_nc(act1, scale);
                    b.store_sb_f32(qkv_buf, idx0, out0);
                    b.store_sb_f32(qkv_buf, idx1, out1);
                },
                |b| {
                    b.store_sb_f32(qkv_buf, idx0, act0);
                    b.store_sb_f32(qkv_buf, idx1, act1);
                    if let Some([alpha, beta, time_bias, ssm_a]) = gates {
                        // Each V-head workgroup owns one gate pair for this token.
                        let first_lane = b.u_eq(lid, c0);
                        b.emit_if(first_lane, |b| {
                            let value_head = b.usub(head_idx, qk_heads);
                            let value_heads = b.usub(num_heads, qk_heads);
                            let token_base = b.umul(tok, value_heads);
                            let gate_index = b.uadd(token_base, value_head);
                            emit_gdn_gates_body(
                                b, alpha, beta, time_bias, ssm_a, gate_index, value_head,
                            );
                        });
                    }
                },
            );
        });

        store_tap_major_k4_channel_state(b, state_buf, &chan0);
        store_tap_major_k4_channel_state(b, state_buf, &chan1);
    });

    b.finish()
}

fn emit_l2_norm_body(
    b: &mut ShaderBuilder,
    vec_buf: u32,
    wg_reduce: Option<u32>,
    lid: u32,
    base: u32,
    head_dim: u32,
    eps: u32,
) {
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);

    let acc_var = b.local_f32_var();
    b.store_var(acc_var, f_zero);

    b.emit_for_range(lid, head_dim, c64, |b, i| {
        let idx = b.uadd(base, i);
        let x = b.load_sb_f32(vec_buf, idx);
        let sq = b.fmul_nc(x, x);
        let prev = b.load_var_f32(acc_var);
        let next = b.fadd_nc(prev, sq);
        b.store_var(acc_var, next);
    });

    let partial = b.load_var_f32(acc_var);
    let sum_sq = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

    let norm = b.f_sqrt(sum_sq);
    let clamped = b.f_max(norm, eps);
    let scale = b.fdiv(f_one, clamped);

    b.emit_for_range(lid, head_dim, c64, |b, i| {
        let idx = b.uadd(base, i);
        let x = b.load_sb_f32(vec_buf, idx);
        let scaled = b.fmul_nc(x, scale);
        b.store_sb_f32(vec_buf, idx, scaled);
    });
}

/// Emits per-head `ClampedL2` normalization SPIR-V 1.6 words (`x *= 1.0 / max(sqrt(sum(x^2)), eps)`).
///
/// Bindings: `0` read-write `vec_inout` (`f32`, `[heads, head_dim]`).
/// Push constants (`3 × u32`): `[heads, head_dim, eps_bits]`. Dispatch: `(1, heads, 1)`.
#[must_use]
pub fn l2_norm_f32() -> Vec<u32> {
    l2_norm_f32_with_subgroup(false)
}

/// Emits per-head `ClampedL2` normalization SPIR-V 1.6 words with optional wave64 subgroup shuffle.
#[must_use]
pub fn l2_norm_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 3);
    let push_var = push_var.unwrap_or(0);
    let vec_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let h = b.load_input_component(wid_vec, 1);

    let heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);
    let eps_bits = b.load_push(push_var, 2);
    let eps = b.bitcast(b.f32_t, eps_bits);

    let h_ok = b.u_lt(h, heads);
    b.emit_if(h_ok, |b| {
        let base = b.umul(h, head_dim);
        emit_l2_norm_body(b, vec_buf, wg_reduce, lid, base, head_dim, eps);
    });

    b.finish()
}

/// Emits batched strided per-head `ClampedL2` normalization SPIR-V 1.6 words (`[tokens, row_stride]`).
///
/// Normalizes `[qk_heads]` heads of width `ssm_head` in-place across `[tokens]` rows separated by
/// `row_stride` elements in a single dispatch.
///
/// Bindings: `0` read-write `qkv_inout` (`f32`).
/// Push constants (`5 × u32`): `[qk_heads, ssm_head, eps_bits, row_stride, tokens]`.
/// Dispatch: `(1, qk_heads, tokens)`.
#[must_use]
pub fn l2_norm_batched_strided_f32() -> Vec<u32> {
    l2_norm_batched_strided_f32_with_subgroup(false)
}

/// Emits batched strided per-head `ClampedL2` normalization with optional wave64 subgroup shuffle.
#[must_use]
pub fn l2_norm_batched_strided_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 5);
    let push_var = push_var.unwrap_or(0);
    let vec_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let h = b.load_input_component(wid_vec, 1);
    let tok = b.load_input_component(wid_vec, 2);

    let qk_heads = b.load_push(push_var, 0);
    let ssm_head = b.load_push(push_var, 1);
    let eps_bits = b.load_push(push_var, 2);
    let row_stride = b.load_push(push_var, 3);
    let tokens = b.load_push(push_var, 4);
    let eps = b.bitcast(b.f32_t, eps_bits);

    let h_ok = b.u_lt(h, qk_heads);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(h_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let tok_off = b.umul(tok, row_stride);
        let head_off = b.umul(h, ssm_head);
        let base = b.uadd(tok_off, head_off);
        emit_l2_norm_body(b, vec_buf, wg_reduce, lid, base, ssm_head, eps);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares GDN recurrent state update arithmetic across standalone and token-indexed batched buffers."
)]
fn emit_gdn_step_body(
    b: &mut ShaderBuilder,
    state_buf: u32,
    q_buf: u32,
    k_buf: u32,
    v_buf: u32,
    alpha_buf: u32,
    beta_buf: u32,
    out_buf: u32,
    wg_reduce: Option<u32>,
    lid: u32,
    row: u32,
    vh: u32,
    v_heads: u32,
    k_heads: u32,
    head_dim: u32,
    scale: u32,
    q_base_off: u32,
    k_base_off: u32,
    v_base_off: u32,
    gate_off: u32,
    out_off: u32,
) {
    let c0 = b.const_u32(0);
    let row_ok = b.u_lt(row, head_dim);
    let vh_ok = b.u_lt(vh, v_heads);
    let k_ok = b.u_ne(k_heads, c0);
    let row_vh_ok = b.logical_and(row_ok, vh_ok);
    let in_bounds = b.logical_and(row_vh_ok, k_ok);

    b.emit_if(in_bounds, |b| {
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);

        let q_div = b.udiv(vh, k_heads);
        let q_mul = b.umul(q_div, k_heads);
        let kh = b.usub(vh, q_mul);

        let kh_dim = b.umul(kh, head_dim);
        let q_base = b.uadd(q_base_off, kh_dim);
        let k_base = b.uadd(k_base_off, kh_dim);
        let v_head_base = b.umul(vh, head_dim);
        let head_state_elems = b.umul(head_dim, head_dim);
        let state_head_base = b.umul(vh, head_state_elems);
        let state_row_off = b.umul(row, head_dim);
        let state_row_base = b.uadd(state_head_base, state_row_off);

        let gate_idx = b.uadd(gate_off, vh);
        let decay = b.load_sb_f32(alpha_buf, gate_idx);
        let beta_val = b.load_sb_f32(beta_buf, gate_idx);
        let v_rel = b.uadd(v_head_base, row);
        let v_idx = b.uadd(v_base_off, v_rel);
        let v_val = b.load_sb_f32(v_buf, v_idx);

        let k_dot_var = b.local_f32_var();
        b.store_var(k_dot_var, f_zero);
        b.emit_for_range(lid, head_dim, c64, |b, col| {
            let s_idx = b.uadd(state_row_base, col);
            let k_idx = b.uadd(k_base, col);
            let s_old = b.load_sb_f32(state_buf, s_idx);
            let s_dec = b.fmul_nc(s_old, decay);
            b.store_sb_f32(state_buf, s_idx, s_dec);
            let kv = b.load_sb_f32(k_buf, k_idx);
            let prod = b.fmul_nc(s_dec, kv);
            let prev = b.load_var_f32(k_dot_var);
            let next = b.fadd_nc(prev, prod);
            b.store_var(k_dot_var, next);
        });
        let partial_k = b.load_var_f32(k_dot_var);
        let dot_k = emit_wg_reduce_64_val(b, wg_reduce, lid, partial_k, false);
        if !b.uses_subgroup_shuffle() {
            b.workgroup_barrier();
        }

        let err = b.fsub_nc(v_val, dot_k);
        let delta = b.fmul_nc(err, beta_val);

        let q_dot_var = b.local_f32_var();
        b.store_var(q_dot_var, f_zero);
        b.emit_for_range(lid, head_dim, c64, |b, col| {
            let s_idx = b.uadd(state_row_base, col);
            let k_idx = b.uadd(k_base, col);
            let q_idx = b.uadd(q_base, col);
            let s_dec = b.load_sb_f32(state_buf, s_idx);
            let kv = b.load_sb_f32(k_buf, k_idx);
            let qv = b.load_sb_f32(q_buf, q_idx);
            let upd = b.fmul_nc(delta, kv);
            let s_new = b.fadd_nc(s_dec, upd);
            b.store_sb_f32(state_buf, s_idx, s_new);
            let q_prod = b.fmul_nc(s_new, qv);
            let prev = b.load_var_f32(q_dot_var);
            let next = b.fadd_nc(prev, q_prod);
            b.store_var(q_dot_var, next);
        });
        let partial_q = b.load_var_f32(q_dot_var);
        let dot_q = emit_wg_reduce_64_val(b, wg_reduce, lid, partial_q, false);

        let is_t0 = b.u_eq(lid, c0);
        b.emit_if(is_t0, |b| {
            let out_v = b.fmul_nc(dot_q, scale);
            let out_idx = b.uadd(out_off, v_rel);
            b.store_sb_f32(out_buf, out_idx, out_v);
        });
    });
}

/// Emits parallel per-head F32 GDN recurrent step SPIR-V 1.6 words (`[num_v_heads, head_dim, head_dim]`).
///
/// Updates each row `(vh, row)` in value-head, value-row, contiguous-key-column order:
/// 1. `S[vh, row, :] *= alpha_decay[vh]` and `dot_k = dot(S[vh, row, :], k[kh, :])`
/// 2. `delta = (v[vh, row] - dot_k) * beta[vh]`
/// 3. `S[vh, row, :] += delta * k[kh, :]` and `out[vh, row] = dot(S[vh, row, :], q[kh, :]) * scale`
///
///    where `kh = vh % num_k_heads`.
///
/// Bindings: `0` read-write `state_inout` (`f32`), `1` read-only `q` (`f32`), `2` read-only `k` (`f32`),
/// `3` read-only `v` (`f32`), `4` read-only `alpha_decay` (`f32`), `5` read-only `beta` (`f32`),
/// `6` writable `out` (`f32`).
/// Push constants (`4 × u32`): `[num_v_heads, num_k_heads, head_dim, scale_bits]`.
/// Dispatch: `(head_dim, num_v_heads, 1)`.
#[must_use]
pub fn gdn_step_f32() -> Vec<u32> {
    gdn_step_f32_with_subgroup(false)
}

/// Emits parallel per-head F32 GDN recurrent step with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn gdn_step_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let q_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let k_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let v_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(5, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(6, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let scale = b.bitcast(b.f32_t, scale_bits);
    let c0 = b.const_u32(0);

    emit_gdn_step_body(
        &mut b, state_buf, q_buf, k_buf, v_buf, alpha_buf, beta_buf, out_buf, wg_reduce, lid, row,
        vh, v_heads, k_heads, head_dim, scale, c0, c0, c0, c0, c0,
    );

    b.finish()
}

/// Emits token-indexed per-head F32 GDN recurrent step SPIR-V 1.6 words for batched prefill.
///
/// Reads `[q, k, v]` packed at offset `0` of `qkv_conv`, reads `alpha_decay`/`beta` at
/// `token_idx * num_v_heads`, updates `state_inout`, and writes `out` at
/// `token_idx * (num_v_heads * head_dim)` without requiring aligned buffer subspans.
///
/// Bindings: `0` read-write `state_inout` (`f32`), `1` read-only `qkv_conv` (`f32`),
/// `2` read-only `alpha_decay` (`f32`, `[tokens, num_v_heads]`),
/// `3` read-only `beta` (`f32`, `[tokens, num_v_heads]`),
/// `4` writable `out` (`f32`, `[tokens, num_v_heads * head_dim]`).
/// Push constants (`5 × u32`): `[num_v_heads, num_k_heads, head_dim, scale_bits, token_idx]`.
/// Dispatch: `(head_dim, num_v_heads, 1)`.
#[must_use]
pub fn gdn_step_batched_token_f32() -> Vec<u32> {
    gdn_step_batched_token_f32_with_subgroup(false)
}

/// Emits token-indexed per-head F32 GDN recurrent step with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn gdn_step_batched_token_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 5);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let qkv_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let token_idx = b.load_push(push_var, 4);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let key_width = b.umul(k_heads, head_dim);
    let two_key_width = b.umul(c2, key_width);
    let val_width = b.umul(v_heads, head_dim);
    let gate_off = b.umul(token_idx, v_heads);
    let out_off = b.umul(token_idx, val_width);

    emit_gdn_step_body(
        &mut b,
        state_buf,
        qkv_buf,
        qkv_buf,
        qkv_buf,
        alpha_buf,
        beta_buf,
        out_buf,
        wg_reduce,
        lid,
        row,
        vh,
        v_heads,
        k_heads,
        head_dim,
        scale,
        c0,
        key_width,
        two_key_width,
        gate_off,
        out_off,
    );

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Encapsulates one register-resident GDN scan token step with exact gdn_step reduction order."
)]
fn emit_gdn_scan_token_step(
    b: &mut ShaderBuilder,
    qkv_buf: u32,
    alpha_buf: u32,
    beta_buf: u32,
    out_buf: u32,
    wg_reduce: Option<u32>,
    lid: u32,
    head_dim: u32,
    scale: u32,
    q_base: u32,
    k_base: u32,
    v_idx: u32,
    gate_idx: u32,
    out_idx: u32,
    s_vars: [u32; 4],
    k_regs: [u32; 4],
    k_dot_var: u32,
    q_dot_var: u32,
) {
    let c0 = b.const_u32(0);
    let f_zero = b.const_f32(0.0);

    let decay = b.load_sb_f32(alpha_buf, gate_idx);
    let beta_val = b.load_sb_f32(beta_buf, gate_idx);
    let v_val = b.load_sb_f32(qkv_buf, v_idx);

    b.store_var(k_dot_var, f_zero);
    for (p, (&s_var, &k_reg)) in s_vars.iter().zip(&k_regs).enumerate() {
        let p_off = b.const_u32(u32::try_from(p * 64).unwrap_or(0));
        let col = b.uadd(lid, p_off);
        let col_ok = b.u_lt(col, head_dim);
        b.emit_if(col_ok, |b| {
            let s_old = b.load_var_f32(s_var);
            let s_dec = b.fmul_nc(s_old, decay);
            b.store_var(s_var, s_dec);
            let k_idx = b.uadd(k_base, col);
            let kv = b.load_sb_f32(qkv_buf, k_idx);
            b.store_var(k_reg, kv);
            let prod = b.fmul_nc(s_dec, kv);
            let prev = b.load_var_f32(k_dot_var);
            let next = b.fadd_nc(prev, prod);
            b.store_var(k_dot_var, next);
        });
    }
    let partial_k = b.load_var_f32(k_dot_var);
    let dot_k = emit_wg_reduce_64_val(b, wg_reduce, lid, partial_k, false);
    if !b.uses_subgroup_shuffle() {
        b.workgroup_barrier();
    }

    let err = b.fsub_nc(v_val, dot_k);
    let delta = b.fmul_nc(err, beta_val);

    b.store_var(q_dot_var, f_zero);
    for (p, (&s_var, &k_reg)) in s_vars.iter().zip(&k_regs).enumerate() {
        let p_off = b.const_u32(u32::try_from(p * 64).unwrap_or(0));
        let col = b.uadd(lid, p_off);
        let col_ok = b.u_lt(col, head_dim);
        b.emit_if(col_ok, |b| {
            let s_dec = b.load_var_f32(s_var);
            let kv = b.load_var_f32(k_reg);
            let q_idx = b.uadd(q_base, col);
            let qv = b.load_sb_f32(qkv_buf, q_idx);
            let upd = b.fmul_nc(delta, kv);
            let s_new = b.fadd_nc(s_dec, upd);
            b.store_var(s_var, s_new);
            let q_prod = b.fmul_nc(s_new, qv);
            let prev = b.load_var_f32(q_dot_var);
            let next = b.fadd_nc(prev, q_prod);
            b.store_var(q_dot_var, next);
        });
    }
    let partial_q = b.load_var_f32(q_dot_var);
    let dot_q = emit_wg_reduce_64_val(b, wg_reduce, lid, partial_q, false);
    if !b.uses_subgroup_shuffle() {
        b.workgroup_barrier();
    }

    let is_t0 = b.u_eq(lid, c0);
    b.emit_if(is_t0, |b| {
        let out_v = b.fmul_nc(dot_q, scale);
        b.store_sb_f32(out_buf, out_idx, out_v);
    });
}

/// Emits single-dispatch register-resident batched F32 GDN recurrent scan SPIR-V 1.6 words.
///
/// Supports `ssm_head <= 256` (up to `4` state floats per lane in a 64-thread workgroup),
/// loading `matrix_state` row `0..ssm_head` into function registers once, scanning `t in 0..tokens`
/// over strided `[tokens, channels]` `qkv_in` while matching [`gdn_step_f32`] reduction order,
/// and writing the final `matrix_state` once after the loop.
///
/// Bindings: `0` read-write `matrix_state` (`f32`), `1` read-only `qkv_in` (`f32`),
/// `2` read-only `alpha_decay` (`f32`, `[tokens, v_heads]`),
/// `3` read-only `beta` (`f32`, `[tokens, v_heads]`),
/// `4` writable `out` (`f32`, `[tokens, v_heads * ssm_head]`).
/// Push constants (`5 × u32`): `[v_heads, k_heads, ssm_head, gdn_scale_bits, tokens]`.
/// Dispatch: `(ssm_head, v_heads, 1)`.
#[must_use]
pub fn gdn_scan_batched_f32() -> Vec<u32> {
    gdn_scan_batched_f32_with_subgroup(false)
}

/// Emits single-dispatch register-resident batched F32 GDN scan with optional wave64 subgroup shuffle.
#[must_use]
pub fn gdn_scan_batched_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 5);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let qkv_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let tokens = b.load_push(push_var, 4);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c256 = b.const_u32(256);
    let row_ok = b.u_lt(row, head_dim);
    let vh_ok = b.u_lt(vh, v_heads);
    let k_ok = b.u_ne(k_heads, c0);
    let dim_ok = b.u_ge(c256, head_dim);
    let row_vh_ok = b.logical_and(row_ok, vh_ok);
    let k_dim_ok = b.logical_and(k_ok, dim_ok);
    let in_bounds = b.logical_and(row_vh_ok, k_dim_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let s_vars: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let k_regs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let k_dot_var = b.local_f32_var();
        let q_dot_var = b.local_f32_var();
        for &v in s_vars.iter().chain(&k_regs) {
            b.store_var(v, f_zero);
        }

        let q_div = b.udiv(vh, k_heads);
        let q_mul = b.umul(q_div, k_heads);
        let kh = b.usub(vh, q_mul);

        let key_width = b.umul(k_heads, head_dim);
        let two_key_width = b.umul(c2, key_width);
        let val_width = b.umul(v_heads, head_dim);
        let channels = b.uadd(two_key_width, val_width);
        let kh_dim = b.umul(kh, head_dim);
        let v_head_base = b.umul(vh, head_dim);
        let v_rel = b.uadd(v_head_base, row);

        let head_state_elems = b.umul(head_dim, head_dim);
        let state_head_base = b.umul(vh, head_state_elems);
        let state_row_off = b.umul(row, head_dim);
        let state_row_base = b.uadd(state_head_base, state_row_off);

        for (p, &s_var) in s_vars.iter().enumerate() {
            let p_off = b.const_u32(u32::try_from(p * 64).unwrap_or(0));
            let col = b.uadd(lid, p_off);
            let col_ok = b.u_lt(col, head_dim);
            b.emit_if(col_ok, |b| {
                let s_idx = b.uadd(state_row_base, col);
                let sv = b.load_sb_f32(state_buf, s_idx);
                b.store_var(s_var, sv);
            });
        }

        b.emit_for_range(c0, tokens, c1, |b, tok| {
            let qkv_tok_base = b.umul(tok, channels);
            let q_base = b.uadd(qkv_tok_base, kh_dim);
            let k_tok_base = b.uadd(qkv_tok_base, key_width);
            let k_base = b.uadd(k_tok_base, kh_dim);
            let v_tok_base = b.uadd(qkv_tok_base, two_key_width);
            let v_idx = b.uadd(v_tok_base, v_rel);
            let gate_tok_base = b.umul(tok, v_heads);
            let gate_idx = b.uadd(gate_tok_base, vh);
            let out_tok_base = b.umul(tok, val_width);
            let out_idx = b.uadd(out_tok_base, v_rel);

            emit_gdn_scan_token_step(
                b, qkv_buf, alpha_buf, beta_buf, out_buf, wg_reduce, lid, head_dim, scale, q_base,
                k_base, v_idx, gate_idx, out_idx, s_vars, k_regs, k_dot_var, q_dot_var,
            );
        });

        for (p, &s_var) in s_vars.iter().enumerate() {
            let p_off = b.const_u32(u32::try_from(p * 64).unwrap_or(0));
            let col = b.uadd(lid, p_off);
            let col_ok = b.u_lt(col, head_dim);
            b.emit_if(col_ok, |b| {
                let s_idx = b.uadd(state_row_base, col);
                let sv = b.load_var_f32(s_var);
                b.store_sb_f32(state_buf, s_idx, sv);
            });
        }
    });

    b.finish()
}

fn emit_gdn_2row_reduce_32(
    b: &mut ShaderBuilder,
    wg_reduce: Option<u32>,
    lid: u32,
    sub_lane: u32,
    half_base: u32,
    val: u32,
) -> u32 {
    if b.uses_subgroup_shuffle() {
        let mut cur = val;
        for mask in [16_u32, 8, 4, 2, 1] {
            let other = b.subgroup_shuffle_xor(b.f32_t, cur, mask);
            cur = b.fadd_nc(cur, other);
        }
        return cur;
    }
    let wg = wg_reduce.unwrap_or(0);
    b.store_wg_f32(wg, lid, val);
    b.workgroup_barrier();
    for stride in [16_u32, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(sub_lane, sc);
        b.emit_if(active, |b| {
            let other_idx = b.uadd(lid, sc);
            let other = b.load_wg_f32(wg, other_idx);
            let cur = b.load_wg_f32(wg, lid);
            let sum = b.fadd_nc(cur, other);
            b.store_wg_f32(wg, lid, sum);
        });
        b.workgroup_barrier();
    }
    let out = b.load_wg_f32(wg, half_base);
    b.workgroup_barrier();
    out
}

/// Emits 2-row/wave64 `vec4` F32 GDN single-token decode step with optional subgroup reduce.
///
/// Requires `head_dim <= 256` and `head_dim % 4 == 0`. Splits the 64-lane wave into two 32-lane
/// halves (`row0 = wid.x * 2`, `row1 = wid.x * 2 + 1`), loading `matrix_state` and `q`/`k` via
/// 128-bit `vec4` transfers and reducing within each 32-lane half with `[16, 8, 4, 2, 1]` XOR
/// shuffles (`0` barriers). Matches [`gdn_scan_batched_2row_vec4_f32_with_subgroup`] at `0 ULP`.
///
/// Bindings: `0` read-write `matrix_state` (`vec4`), `1` read-only `qkv` (`vec4`),
/// `2` read-only `alpha_decay` (`f32`), `3` read-only `beta` (`f32`), `4` writable `out` (`f32`).
/// Push constants (`4 × u32`): `[v_heads, k_heads, head_dim, scale_bits]`.
/// Dispatch: `(head_dim.div_ceil(2), v_heads, 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "2-row/wave64 vec4 single-token GDN decode kernel with optional subgroup XOR reduce."
)]
pub fn gdn_step_2row_vec4_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadWrite);
    let qkv_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row_pair = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c5 = b.const_u32(5);
    let c31 = b.const_u32(31);
    let c32 = b.const_u32(32);
    let c256 = b.const_u32(256);

    let row_base = b.umul(row_pair, c2);
    let wg_row_ok = b.u_lt(row_base, head_dim);
    let vh_ok = b.u_lt(vh, v_heads);
    let k_ok = b.u_ne(k_heads, c0);
    let dim_ok = b.u_ge(c256, head_dim);
    let dim_mod4 = b.uand(head_dim, c3);
    let dim_aligned = b.u_eq(dim_mod4, c0);
    let wg0 = b.logical_and(wg_row_ok, vh_ok);
    let wg1 = b.logical_and(dim_ok, dim_aligned);
    let wg2 = b.logical_and(k_ok, wg1);
    let wg_ok = b.logical_and(wg0, wg2);

    b.emit_if(wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let half = b.ushr(lid, c5);
        let sub_lane = b.uand(lid, c31);
        let half_base = b.umul(half, c32);
        let row = b.uadd(row_base, half);
        let row_ok = b.u_lt(row, head_dim);

        let q_div = b.udiv(vh, k_heads);
        let q_mul = b.umul(q_div, k_heads);
        let kh = b.usub(vh, q_mul);

        let vec_cols = b.ushr(head_dim, c2);
        let key_vec_width = b.umul(k_heads, vec_cols);
        let two_key_vec_width = b.umul(c2, key_vec_width);
        let kh_vec = b.umul(kh, vec_cols);
        let q_vec_base = kh_vec;
        let k_vec_base = b.uadd(key_vec_width, kh_vec);
        let v_head_vec_base = b.umul(vh, vec_cols);
        let v_vec_base = b.uadd(two_key_vec_width, v_head_vec_base);

        let head_state_vecs = b.umul(head_dim, vec_cols);
        let state_head_vecs = b.umul(vh, head_state_vecs);
        let row_safe = b.select(b.u32_t, row_ok, row, c0);
        let state_row_vecs = b.umul(row_safe, vec_cols);
        let state_row_vec_base = b.uadd(state_head_vecs, state_row_vecs);

        let decay = b.load_sb_f32(alpha_buf, vh);
        let beta_val = b.load_sb_f32(beta_buf, vh);
        let v_vec_off = b.ushr(row_safe, c2);
        let v_comp = b.uand(row_safe, c3);
        let v_vec_idx = b.uadd(v_vec_base, v_vec_off);
        let v_vec = b.load_sb_vec4(qkv_buf, v_vec_idx);
        let v_comps = [0_u32, 1, 2, 3].map(|c| b.composite_extract(b.f32_t, v_vec, c));
        let v_val = select_four_f32(b, v_comp, v_comps);

        let s_dec_vars: [u32; 8] = std::array::from_fn(|_| b.local_f32_var());
        let k_vars: [u32; 8] = std::array::from_fn(|_| b.local_f32_var());
        let k_dot_var = b.local_f32_var();
        b.store_var(k_dot_var, f_zero);

        for p in 0_u32..2 {
            let p_off = b.const_u32(p * 32);
            let vc = b.uadd(sub_lane, p_off);
            let vc_lt = b.u_lt(vc, vec_cols);
            let vec_ok = b.logical_and(row_ok, vc_lt);
            b.emit_if(vec_ok, |b| {
                let s_vidx = b.uadd(state_row_vec_base, vc);
                let k_vidx = b.uadd(k_vec_base, vc);
                let state_v = b.load_sb_vec4(state_buf, s_vidx);
                let key_v = b.load_sb_vec4(qkv_buf, k_vidx);
                let base_i = usize::try_from(p * 4).unwrap_or(0);
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let s_c = b.composite_extract(b.f32_t, state_v, c);
                    let k_c = b.composite_extract(b.f32_t, key_v, c);
                    let decayed_s = b.fmul_nc(s_c, decay);
                    b.store_var(s_dec_vars[base_i + ci], decayed_s);
                    b.store_var(k_vars[base_i + ci], k_c);
                    let prod = b.fmul_nc(decayed_s, k_c);
                    let prev = b.load_var_f32(k_dot_var);
                    let sum = b.fadd_nc(prev, prod);
                    b.store_var(k_dot_var, sum);
                }
            });
        }

        let k_dot_partial = b.load_var_f32(k_dot_var);
        let dot_k = emit_gdn_2row_reduce_32(b, wg_reduce, lid, sub_lane, half_base, k_dot_partial);
        let err = b.fsub_nc(v_val, dot_k);
        let delta = b.fmul_nc(err, beta_val);

        let q_dot_var = b.local_f32_var();
        b.store_var(q_dot_var, f_zero);
        for p in 0_u32..2 {
            let p_off = b.const_u32(p * 32);
            let vc = b.uadd(sub_lane, p_off);
            let vc_lt = b.u_lt(vc, vec_cols);
            let vec_ok = b.logical_and(row_ok, vc_lt);
            b.emit_if(vec_ok, |b| {
                let s_vidx = b.uadd(state_row_vec_base, vc);
                let q_vidx = b.uadd(q_vec_base, vc);
                let q_vec = b.load_sb_vec4(qkv_buf, q_vidx);
                let base_i = usize::try_from(p * 4).unwrap_or(0);
                let mut new_comps = [f_zero; 4];
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let s_dec = b.load_var_f32(s_dec_vars[base_i + ci]);
                    let k_c = b.load_var_f32(k_vars[base_i + ci]);
                    let q_c = b.composite_extract(b.f32_t, q_vec, c);
                    let upd = b.fmul_nc(delta, k_c);
                    let s_new = b.fadd_nc(s_dec, upd);
                    new_comps[ci] = s_new;
                    let q_prod = b.fmul_nc(s_new, q_c);
                    let prev = b.load_var_f32(q_dot_var);
                    let sum = b.fadd_nc(prev, q_prod);
                    b.store_var(q_dot_var, sum);
                }
                let s_new_vec = b.composite_construct(b.vec4f32_t, &new_comps);
                b.store_sb_vec4(state_buf, s_vidx, s_new_vec);
            });
        }

        let q_dot_partial = b.load_var_f32(q_dot_var);
        let dot_q = emit_gdn_2row_reduce_32(b, wg_reduce, lid, sub_lane, half_base, q_dot_partial);
        let is_sub0 = b.u_eq(sub_lane, c0);
        let write_ok = b.logical_and(is_sub0, row_ok);
        b.emit_if(write_ok, |b| {
            let v_head_base = b.umul(vh, head_dim);
            let out_idx = b.uadd(v_head_base, row);
            let out_val = b.fmul_nc(dot_q, scale);
            b.store_sb_f32(out_buf, out_idx, out_val);
        });
    });

    b.finish()
}

/// Emits 2-row/wave64 `vec4` register-resident batched F32 GDN scan matching [`gdn_step_2row_vec4_f32_with_subgroup`] at `0 ULP`.
///
/// Bindings: `0` read-write `matrix_state` (`vec4`), `1` read-only `qkv_in` (`vec4`),
/// `2` read-only `alpha_decay` (`f32`), `3` read-only `beta` (`f32`), `4` writable `out` (`f32`).
/// Push constants (`5 × u32`): `[v_heads, k_heads, ssm_head, gdn_scale_bits, tokens]`.
/// Dispatch: `(ssm_head.div_ceil(2), v_heads, 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "2-row/wave64 vec4 register-resident batched GDN scan matching gdn_step_2row_vec4."
)]
pub fn gdn_scan_batched_2row_vec4_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 5);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadWrite);
    let qkv_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row_pair = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let tokens = b.load_push(push_var, 4);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c5 = b.const_u32(5);
    let c31 = b.const_u32(31);
    let c32 = b.const_u32(32);
    let c256 = b.const_u32(256);

    let row_base = b.umul(row_pair, c2);
    let wg_row_ok = b.u_lt(row_base, head_dim);
    let vh_ok = b.u_lt(vh, v_heads);
    let k_ok = b.u_ne(k_heads, c0);
    let dim_ok = b.u_ge(c256, head_dim);
    let dim_mod4 = b.uand(head_dim, c3);
    let dim_aligned = b.u_eq(dim_mod4, c0);
    let wg0 = b.logical_and(wg_row_ok, vh_ok);
    let wg1 = b.logical_and(dim_ok, dim_aligned);
    let wg2 = b.logical_and(k_ok, wg1);
    let wg_ok = b.logical_and(wg0, wg2);

    b.emit_if(wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let half = b.ushr(lid, c5);
        let sub_lane = b.uand(lid, c31);
        let half_base = b.umul(half, c32);
        let row = b.uadd(row_base, half);
        let row_ok = b.u_lt(row, head_dim);
        let row_safe = b.select(b.u32_t, row_ok, row, c0);

        let q_div = b.udiv(vh, k_heads);
        let q_mul = b.umul(q_div, k_heads);
        let kh = b.usub(vh, q_mul);

        let vec_cols = b.ushr(head_dim, c2);
        let key_vec_width = b.umul(k_heads, vec_cols);
        let two_key_vec_width = b.umul(c2, key_vec_width);
        let val_vec_width = b.umul(v_heads, vec_cols);
        let channel_vecs = b.uadd(two_key_vec_width, val_vec_width);
        let kh_vec = b.umul(kh, vec_cols);
        let v_head_vec_base = b.umul(vh, vec_cols);
        let val_width = b.umul(v_heads, head_dim);
        let v_head_base = b.umul(vh, head_dim);
        let v_rel = b.uadd(v_head_base, row_safe);
        let v_vec_off = b.ushr(row_safe, c2);
        let v_comp = b.uand(row_safe, c3);

        let head_state_vecs = b.umul(head_dim, vec_cols);
        let state_head_vecs = b.umul(vh, head_state_vecs);
        let state_row_vecs = b.umul(row_safe, vec_cols);
        let state_row_vec_base = b.uadd(state_head_vecs, state_row_vecs);

        let s_vars: [u32; 8] = std::array::from_fn(|_| b.local_f32_var());
        let k_regs: [u32; 8] = std::array::from_fn(|_| b.local_f32_var());
        let k_dot_var = b.local_f32_var();
        let q_dot_var = b.local_f32_var();
        for &v in s_vars.iter().chain(&k_regs) {
            b.store_var(v, f_zero);
        }

        for p in 0_u32..2 {
            let p_off = b.const_u32(p * 32);
            let vc = b.uadd(sub_lane, p_off);
            let vc_lt = b.u_lt(vc, vec_cols);
            let vec_ok = b.logical_and(row_ok, vc_lt);
            b.emit_if(vec_ok, |b| {
                let s_vidx = b.uadd(state_row_vec_base, vc);
                let state_v = b.load_sb_vec4(state_buf, s_vidx);
                let base_i = usize::try_from(p * 4).unwrap_or(0);
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let sv = b.composite_extract(b.f32_t, state_v, c);
                    b.store_var(s_vars[base_i + ci], sv);
                }
            });
        }

        b.emit_for_range(c0, tokens, c1, |b, tok| {
            let qkv_tok_vec = b.umul(tok, channel_vecs);
            let q_vec_base = b.uadd(qkv_tok_vec, kh_vec);
            let k_tok_vec = b.uadd(qkv_tok_vec, key_vec_width);
            let k_vec_base = b.uadd(k_tok_vec, kh_vec);
            let v_tok_vec = b.uadd(qkv_tok_vec, two_key_vec_width);
            let v_vec_base = b.uadd(v_tok_vec, v_head_vec_base);
            let gate_tok = b.umul(tok, v_heads);
            let gate_idx = b.uadd(gate_tok, vh);
            let out_tok = b.umul(tok, val_width);
            let out_idx = b.uadd(out_tok, v_rel);

            let decay = b.load_sb_f32(alpha_buf, gate_idx);
            let beta_val = b.load_sb_f32(beta_buf, gate_idx);
            let v_vec_idx = b.uadd(v_vec_base, v_vec_off);
            let v_vec = b.load_sb_vec4(qkv_buf, v_vec_idx);
            let v_comps = [0_u32, 1, 2, 3].map(|c| b.composite_extract(b.f32_t, v_vec, c));
            let v_val = select_four_f32(b, v_comp, v_comps);

            b.store_var(k_dot_var, f_zero);
            for p in 0_u32..2 {
                let p_off = b.const_u32(p * 32);
                let vc = b.uadd(sub_lane, p_off);
                let vc_lt = b.u_lt(vc, vec_cols);
                let vec_ok = b.logical_and(row_ok, vc_lt);
                b.emit_if(vec_ok, |b| {
                    let k_vidx = b.uadd(k_vec_base, vc);
                    let key_v = b.load_sb_vec4(qkv_buf, k_vidx);
                    let base_i = usize::try_from(p * 4).unwrap_or(0);
                    for c in 0_u32..4 {
                        let ci = usize::try_from(c).unwrap_or(0);
                        let s_old = b.load_var_f32(s_vars[base_i + ci]);
                        let decayed_s = b.fmul_nc(s_old, decay);
                        b.store_var(s_vars[base_i + ci], decayed_s);
                        let k_c = b.composite_extract(b.f32_t, key_v, c);
                        b.store_var(k_regs[base_i + ci], k_c);
                        let prod = b.fmul_nc(decayed_s, k_c);
                        let prev = b.load_var_f32(k_dot_var);
                        let sum = b.fadd_nc(prev, prod);
                        b.store_var(k_dot_var, sum);
                    }
                });
            }

            let k_dot_partial = b.load_var_f32(k_dot_var);
            let dot_k =
                emit_gdn_2row_reduce_32(b, wg_reduce, lid, sub_lane, half_base, k_dot_partial);
            let err = b.fsub_nc(v_val, dot_k);
            let delta = b.fmul_nc(err, beta_val);

            b.store_var(q_dot_var, f_zero);
            for p in 0_u32..2 {
                let p_off = b.const_u32(p * 32);
                let vc = b.uadd(sub_lane, p_off);
                let vc_lt = b.u_lt(vc, vec_cols);
                let vec_ok = b.logical_and(row_ok, vc_lt);
                b.emit_if(vec_ok, |b| {
                    let q_vidx = b.uadd(q_vec_base, vc);
                    let q_vec = b.load_sb_vec4(qkv_buf, q_vidx);
                    let base_i = usize::try_from(p * 4).unwrap_or(0);
                    for c in 0_u32..4 {
                        let ci = usize::try_from(c).unwrap_or(0);
                        let s_dec = b.load_var_f32(s_vars[base_i + ci]);
                        let k_c = b.load_var_f32(k_regs[base_i + ci]);
                        let q_c = b.composite_extract(b.f32_t, q_vec, c);
                        let upd = b.fmul_nc(delta, k_c);
                        let s_new = b.fadd_nc(s_dec, upd);
                        b.store_var(s_vars[base_i + ci], s_new);
                        let q_prod = b.fmul_nc(s_new, q_c);
                        let prev = b.load_var_f32(q_dot_var);
                        let sum = b.fadd_nc(prev, q_prod);
                        b.store_var(q_dot_var, sum);
                    }
                });
            }

            let q_dot_partial = b.load_var_f32(q_dot_var);
            let dot_q =
                emit_gdn_2row_reduce_32(b, wg_reduce, lid, sub_lane, half_base, q_dot_partial);
            let is_sub0 = b.u_eq(sub_lane, c0);
            let write_ok = b.logical_and(is_sub0, row_ok);
            b.emit_if(write_ok, |b| {
                let out_val = b.fmul_nc(dot_q, scale);
                b.store_sb_f32(out_buf, out_idx, out_val);
            });
        });

        for p in 0_u32..2 {
            let p_off = b.const_u32(p * 32);
            let vc = b.uadd(sub_lane, p_off);
            let vc_lt = b.u_lt(vc, vec_cols);
            let vec_ok = b.logical_and(row_ok, vc_lt);
            b.emit_if(vec_ok, |b| {
                let s_vidx = b.uadd(state_row_vec_base, vc);
                let base_i = usize::try_from(p * 4).unwrap_or(0);
                let vec_vals = [
                    b.load_var_f32(s_vars[base_i]),
                    b.load_var_f32(s_vars[base_i + 1]),
                    b.load_var_f32(s_vars[base_i + 2]),
                    b.load_var_f32(s_vars[base_i + 3]),
                ];
                let s_vec = b.composite_construct(b.vec4f32_t, &vec_vals);
                b.store_sb_vec4(state_buf, s_vidx, s_vec);
            });
        }
    });

    b.finish()
}

/// Emits specialized `head_dim == 128` 4-row/workgroup (`[32, 4, 1]`) `vec4` F32 GDN single-token decode step.
///
/// Eliminates the `p = 0..2` loop, halves per-lane `s`/`k` registers (`8 -> 4`), and maps each 32-lane
/// row slice directly to `vec_cols = 32` (`[16, 8, 4, 2, 1]` subgroup XOR reduce, `0` barriers).
///
/// Bindings: `0` read-write `matrix_state` (`vec4`), `1` read-only `qkv` (`vec4`),
/// `2` read-only `alpha_decay` (`f32`), `3` read-only `beta` (`f32`), `4` writable `out` (`f32`).
/// Push constants (`4 × u32`): `[v_heads, k_heads, head_dim, scale_bits]`.
/// Dispatch: `(head_dim / 4, v_heads, 1)` (`(32, v_heads, 1)`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Specialized head_dim == 128 4-row/workgroup vec4 GDN single-token decode kernel."
)]
pub fn gdn_step_4row_d128_vec4_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadWrite);
    let qkv_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(128));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let sub_lane = b.load_input_component(lid_vec, 0);
    let wy = b.load_input_component(lid_vec, 1);
    let row_tile = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c32 = b.const_u32(32);
    let c128 = b.const_u32(128);

    let row_base = b.umul(row_tile, c4);
    let wg_row_ok = b.u_lt(row_base, head_dim);
    let vh_ok = b.u_lt(vh, v_heads);
    let k_ok = b.u_ne(k_heads, c0);
    let dim_ok = b.u_eq(head_dim, c128);
    let wg0 = b.logical_and(wg_row_ok, vh_ok);
    let wg1 = b.logical_and(k_ok, dim_ok);
    let wg_ok = b.logical_and(wg0, wg1);

    b.emit_if(wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let row_reduce_base = b.umul(wy, c32);
        let tid = b.uadd(row_reduce_base, sub_lane);
        let row = b.uadd(row_base, wy);

        let q_div = b.udiv(vh, k_heads);
        let q_mul = b.umul(q_div, k_heads);
        let kh = b.usub(vh, q_mul);

        let vec_cols = c32;
        let key_vec_width = b.umul(k_heads, vec_cols);
        let two_key_vec_width = b.umul(c2, key_vec_width);
        let kh_vec = b.umul(kh, vec_cols);
        let q_vec_base = kh_vec;
        let k_vec_base = b.uadd(key_vec_width, kh_vec);
        let v_head_vec_base = b.umul(vh, vec_cols);
        let v_vec_base = b.uadd(two_key_vec_width, v_head_vec_base);

        let head_state_vecs = b.umul(head_dim, vec_cols);
        let state_head_vecs = b.umul(vh, head_state_vecs);
        let state_row_vecs = b.umul(row, vec_cols);
        let state_row_vec_base = b.uadd(state_head_vecs, state_row_vecs);

        let decay = b.load_sb_f32(alpha_buf, vh);
        let beta_val = b.load_sb_f32(beta_buf, vh);
        let v_vec_off = b.ushr(row, c2);
        let v_comp = b.uand(row, c3);
        let v_vec_idx = b.uadd(v_vec_base, v_vec_off);
        let v_vec = b.load_sb_vec4(qkv_buf, v_vec_idx);
        let v_comps = [0_u32, 1, 2, 3].map(|c| b.composite_extract(b.f32_t, v_vec, c));
        let v_val = select_four_f32(b, v_comp, v_comps);

        let s_dec_vars: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let k_vars: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let k_dot_var = b.local_f32_var();
        b.store_var(k_dot_var, f_zero);

        let s_vidx = b.uadd(state_row_vec_base, sub_lane);
        let k_vidx = b.uadd(k_vec_base, sub_lane);
        let state_v = b.load_sb_vec4(state_buf, s_vidx);
        let key_v = b.load_sb_vec4(qkv_buf, k_vidx);
        for c in 0_u32..4 {
            let ci = usize::try_from(c).unwrap_or(0);
            let s_c = b.composite_extract(b.f32_t, state_v, c);
            let k_c = b.composite_extract(b.f32_t, key_v, c);
            let decayed_s = b.fmul_nc(s_c, decay);
            b.store_var(s_dec_vars[ci], decayed_s);
            b.store_var(k_vars[ci], k_c);
            let prod = b.fmul_nc(decayed_s, k_c);
            let prev = b.load_var_f32(k_dot_var);
            let sum = b.fadd_nc(prev, prod);
            b.store_var(k_dot_var, sum);
        }

        let k_dot_partial = b.load_var_f32(k_dot_var);
        let dot_k =
            emit_gdn_2row_reduce_32(b, wg_reduce, tid, sub_lane, row_reduce_base, k_dot_partial);
        let err = b.fsub_nc(v_val, dot_k);
        let delta = b.fmul_nc(err, beta_val);

        let q_dot_var = b.local_f32_var();
        b.store_var(q_dot_var, f_zero);
        let q_vidx = b.uadd(q_vec_base, sub_lane);
        let q_vec = b.load_sb_vec4(qkv_buf, q_vidx);
        let mut new_comps = [f_zero; 4];
        for c in 0_u32..4 {
            let ci = usize::try_from(c).unwrap_or(0);
            let s_dec = b.load_var_f32(s_dec_vars[ci]);
            let k_c = b.load_var_f32(k_vars[ci]);
            let q_c = b.composite_extract(b.f32_t, q_vec, c);
            let upd = b.fmul_nc(delta, k_c);
            let s_new = b.fadd_nc(s_dec, upd);
            new_comps[ci] = s_new;
            let q_prod = b.fmul_nc(s_new, q_c);
            let prev = b.load_var_f32(q_dot_var);
            let sum = b.fadd_nc(prev, q_prod);
            b.store_var(q_dot_var, sum);
        }
        let s_new_vec = b.composite_construct(b.vec4f32_t, &new_comps);
        b.store_sb_vec4(state_buf, s_vidx, s_new_vec);

        let q_dot_partial = b.load_var_f32(q_dot_var);
        let dot_q =
            emit_gdn_2row_reduce_32(b, wg_reduce, tid, sub_lane, row_reduce_base, q_dot_partial);
        let is_sub0 = b.u_eq(sub_lane, c0);
        b.emit_if(is_sub0, |b| {
            let v_head_base = b.umul(vh, head_dim);
            let out_idx = b.uadd(v_head_base, row);
            let out_val = b.fmul_nc(dot_q, scale);
            b.store_sb_f32(out_buf, out_idx, out_val);
        });
    });

    b.finish_with_local_size([32, 4, 1])
}

/// Emits specialized `head_dim == 128` 4-row/workgroup (`[32, 4, 1]`) `vec4` batched F32 GDN scan.
///
/// Uses `4 KiB` cooperative 4-token `Q`/`K` workgroup staging (`4x` fewer `Q`/`K` global reads
/// across 4 rows and `4x` fewer dynamic workgroup barriers, `0 ULP`).
///
/// Bindings: `0` read-write `matrix_state` (`vec4`), `1` read-only `qkv_in` (`vec4`),
/// `2` read-only `alpha_decay` (`f32`), `3` read-only `beta` (`f32`), `4` writable `out` (`f32`).
/// Push constants (`5 × u32`): `[v_heads, k_heads, ssm_head, gdn_scale_bits, tokens]`.
/// Dispatch: `(ssm_head / 4, v_heads, 1)` (`(32, v_heads, 1)`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Parameterizes GDN batched 4-row d128 scan across plain and checkpoint/replay modes."
)]
fn emit_gdn_scan_batched_4row_d128_vec4_impl(
    use_subgroup_shuffle: bool,
    with_replay: bool,
) -> Vec<u32> {
    let push_count = if with_replay { 7 } else { 5 };
    let (mut b, push_var) =
        ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, push_count);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadWrite);
    let qkv_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);
    let replay_buf =
        with_replay.then(|| b.storage_buffer(5, ElemType::Vec4, AccessMode::ReadWrite));
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(128));
    let smem_qk = b.workgroup_vec4_array(256);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let sub_lane = b.load_input_component(lid_vec, 0);
    let wy = b.load_input_component(lid_vec, 1);
    let row_tile = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let tokens = b.load_push(push_var, 4);
    let snapshot_step = with_replay.then(|| b.load_push(push_var, 5));
    let replay_mode = with_replay.then(|| b.load_push(push_var, 6));
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c6 = b.const_u32(6);
    let c32 = b.const_u32(32);
    let c128 = b.const_u32(128);

    let row_base = b.umul(row_tile, c4);
    let wg_row_ok = b.u_lt(row_base, head_dim);
    let vh_ok = b.u_lt(vh, v_heads);
    let k_ok = b.u_ne(k_heads, c0);
    let dim_ok = b.u_eq(head_dim, c128);
    let wg0 = b.logical_and(wg_row_ok, vh_ok);
    let wg1 = b.logical_and(k_ok, dim_ok);
    let wg_ok = b.logical_and(wg0, wg1);

    b.emit_if(wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let row_reduce_base = b.umul(wy, c32);
        let tid = b.uadd(row_reduce_base, sub_lane);
        let row = b.uadd(row_base, wy);

        let q_div = b.udiv(vh, k_heads);
        let q_mul = b.umul(q_div, k_heads);
        let kh = b.usub(vh, q_mul);

        let vec_cols = c32;
        let key_vec_width = b.umul(k_heads, vec_cols);
        let two_key_vec_width = b.umul(c2, key_vec_width);
        let val_vec_width = b.umul(v_heads, vec_cols);
        let channel_vecs = b.uadd(two_key_vec_width, val_vec_width);
        let kh_vec = b.umul(kh, vec_cols);
        let v_head_vec_base = b.umul(vh, vec_cols);
        let val_width = b.umul(v_heads, head_dim);
        let v_head_base = b.umul(vh, head_dim);
        let v_rel = b.uadd(v_head_base, row);
        let v_vec_off = b.ushr(row, c2);
        let v_comp = b.uand(row, c3);

        let head_state_vecs = b.umul(head_dim, vec_cols);
        let state_head_vecs = b.umul(vh, head_state_vecs);
        let state_row_vecs = b.umul(row, vec_cols);
        let state_row_vec_base = b.uadd(state_head_vecs, state_row_vecs);

        let s_vars: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let k_regs: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let k_dot_var = b.local_f32_var();
        let q_dot_var = b.local_f32_var();

        let s_vidx_init = b.uadd(state_row_vec_base, sub_lane);
        let state_v_init = if let (Some(rb), Some(mode)) = (replay_buf, replay_mode) {
            let is_restore = b.u_ne(mode, c0);
            let s_from_state = b.load_sb_vec4(state_buf, s_vidx_init);
            let s_from_replay = b.load_sb_vec4(rb, s_vidx_init);
            b.select(b.vec4f32_t, is_restore, s_from_replay, s_from_state)
        } else {
            b.load_sb_vec4(state_buf, s_vidx_init)
        };
        for c in 0_u32..4 {
            let ci = usize::try_from(c).unwrap_or(0);
            let sv = b.composite_extract(b.f32_t, state_v_init, c);
            b.store_var(s_vars[ci], sv);
            b.store_var(k_regs[ci], f_zero);
        }

        let is_sub0 = b.u_eq(sub_lane, c0);
        let stage_smem_base = b.ushl(wy, c6);
        let q_stage_smem = b.uadd(stage_smem_base, sub_lane);
        let k_stage_smem = b.uadd(q_stage_smem, c32);
        let do_snapshot = replay_mode.map(|mode| b.u_eq(mode, c0));

        b.emit_for_range(c0, tokens, c4, |b, tok_base| {
            let stage_tok = b.uadd(tok_base, wy);
            let stage_in_bounds = b.u_lt(stage_tok, tokens);
            b.emit_if(stage_in_bounds, |b| {
                let tok_qkv_vec_base = b.umul(stage_tok, channel_vecs);
                let q_vec_base = b.uadd(tok_qkv_vec_base, kh_vec);
                let k_vec_base = b.uadd(q_vec_base, key_vec_width);
                let q_vidx = b.uadd(q_vec_base, sub_lane);
                let k_vidx = b.uadd(k_vec_base, sub_lane);
                let qv = b.load_sb_vec4(qkv_buf, q_vidx);
                let kv = b.load_sb_vec4(qkv_buf, k_vidx);
                b.store_wg_vec4(smem_qk, q_stage_smem, qv);
                b.store_wg_vec4(smem_qk, k_stage_smem, kv);
            });
            b.workgroup_barrier();

            let rem = b.usub(tokens, tok_base);
            let lt4 = b.u_lt(rem, c4);
            let chunk_len = b.select(b.u32_t, lt4, rem, c4);
            b.emit_for_range(c0, chunk_len, c1, |b, t_off| {
                let tok = b.uadd(tok_base, t_off);
                let smem_tok_base = b.ushl(t_off, c6);
                let q_smem_idx = b.uadd(smem_tok_base, sub_lane);
                let k_smem_idx = b.uadd(q_smem_idx, c32);

                let tok_qkv_vec_base = b.umul(tok, channel_vecs);
                let v_tok_base = b.uadd(tok_qkv_vec_base, two_key_vec_width);
                let v_head_tok = b.uadd(v_tok_base, v_head_vec_base);
                let v_vec_idx = b.uadd(v_head_tok, v_vec_off);
                let head_tok_base = b.umul(tok, v_heads);
                let gate_idx = b.uadd(head_tok_base, vh);
                let tok_val_base = b.umul(tok, val_width);
                let out_idx = b.uadd(tok_val_base, v_rel);

                let decay = b.load_sb_f32(alpha_buf, gate_idx);
                let beta_val = b.load_sb_f32(beta_buf, gate_idx);
                let v_vec = b.load_sb_vec4(qkv_buf, v_vec_idx);
                let v_comps = [0_u32, 1, 2, 3].map(|c| b.composite_extract(b.f32_t, v_vec, c));
                let v_val = select_four_f32(b, v_comp, v_comps);

                b.store_var(k_dot_var, f_zero);
                let key_v = b.load_wg_vec4(smem_qk, k_smem_idx);
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let s_old = b.load_var_f32(s_vars[ci]);
                    let decayed_s = b.fmul_nc(s_old, decay);
                    b.store_var(s_vars[ci], decayed_s);
                    let k_c = b.composite_extract(b.f32_t, key_v, c);
                    b.store_var(k_regs[ci], k_c);
                    let prod = b.fmul_nc(decayed_s, k_c);
                    let prev = b.load_var_f32(k_dot_var);
                    let sum = b.fadd_nc(prev, prod);
                    b.store_var(k_dot_var, sum);
                }

                let k_dot_partial = b.load_var_f32(k_dot_var);
                let dot_k = emit_gdn_2row_reduce_32(
                    b,
                    wg_reduce,
                    tid,
                    sub_lane,
                    row_reduce_base,
                    k_dot_partial,
                );
                let err = b.fsub_nc(v_val, dot_k);
                let delta = b.fmul_nc(err, beta_val);

                b.store_var(q_dot_var, f_zero);
                let q_vec = b.load_wg_vec4(smem_qk, q_smem_idx);
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let s_dec = b.load_var_f32(s_vars[ci]);
                    let k_c = b.load_var_f32(k_regs[ci]);
                    let q_c = b.composite_extract(b.f32_t, q_vec, c);
                    let upd = b.fmul_nc(delta, k_c);
                    let s_new = b.fadd_nc(s_dec, upd);
                    b.store_var(s_vars[ci], s_new);
                    let q_prod = b.fmul_nc(s_new, q_c);
                    let prev = b.load_var_f32(q_dot_var);
                    let sum = b.fadd_nc(prev, q_prod);
                    b.store_var(q_dot_var, sum);
                }

                let q_dot_partial = b.load_var_f32(q_dot_var);
                let dot_q = emit_gdn_2row_reduce_32(
                    b,
                    wg_reduce,
                    tid,
                    sub_lane,
                    row_reduce_base,
                    q_dot_partial,
                );
                b.emit_if(is_sub0, |b| {
                    let out_val = b.fmul_nc(dot_q, scale);
                    b.store_sb_f32(out_buf, out_idx, out_val);
                });

                if let (Some(rb), Some(snap_step), Some(snap_flag)) =
                    (replay_buf, snapshot_step, do_snapshot)
                {
                    let is_snap_tok = b.u_eq(tok, snap_step);
                    let capture = b.logical_and(snap_flag, is_snap_tok);
                    b.emit_if(capture, |b| {
                        let snap_vals = [
                            b.load_var_f32(s_vars[0]),
                            b.load_var_f32(s_vars[1]),
                            b.load_var_f32(s_vars[2]),
                            b.load_var_f32(s_vars[3]),
                        ];
                        let snap_vec = b.composite_construct(b.vec4f32_t, &snap_vals);
                        b.store_sb_vec4(rb, s_vidx_init, snap_vec);
                    });
                }
            });
            b.workgroup_barrier();
        });

        let vec_vals = [
            b.load_var_f32(s_vars[0]),
            b.load_var_f32(s_vars[1]),
            b.load_var_f32(s_vars[2]),
            b.load_var_f32(s_vars[3]),
        ];
        let s_vec = b.composite_construct(b.vec4f32_t, &vec_vals);
        b.store_sb_vec4(state_buf, s_vidx_init, s_vec);
    });

    b.finish_with_local_size([32, 4, 1])
}

/// Emits specialized `head_dim == 128` 4-row/workgroup `vec4` register-resident batched F32 GDN scan.
#[must_use]
pub fn gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    emit_gdn_scan_batched_4row_d128_vec4_impl(use_subgroup_shuffle, false)
}

/// Emits batched 4-row `d=128` `vec4` GDN scan with checkpoint snapshot/replay support.
///
/// Bindings: `0..4` match [`gdn_scan_batched_4row_d128_vec4_f32_with_subgroup`], plus
/// `5` read-write `replay_state` (`vec4`).
/// Push constants (`7 × u32`): `[v_heads, k_heads, ssm_head, gdn_scale_bits, tokens, snapshot_step, mode]`
/// where `mode == 0` snapshots live state after processing token `snapshot_step` and `mode != 0`
/// initializes state from `replay_state` before running the scan.
/// Dispatch: `(ssm_head / 4, v_heads, 1)`.
#[must_use]
pub fn gdn_scan_batched_4row_d128_vec4_replay_f32_with_subgroup(
    use_subgroup_shuffle: bool,
) -> Vec<u32> {
    emit_gdn_scan_batched_4row_d128_vec4_impl(use_subgroup_shuffle, true)
}

/// Chunk length (`C = 16`) for [`gdn_wy_chunk_d128_f32_with_subgroup`].
pub const GDN_WY_CHUNK_TOKENS: u32 = 16;

#[expect(
    clippy::too_many_arguments,
    reason = "Accumulates a 128-element dot product between two LDS vec4 vectors."
)]
fn emit_lds_vec4_dot_d128(
    b: &mut ShaderBuilder,
    smem_a: u32,
    base_a: u32,
    smem_b: u32,
    base_b: u32,
    c0: u32,
    c1: u32,
    c32: u32,
) -> u32 {
    let f_zero = b.const_f32(0.0);
    let acc = b.local_f32_var();
    b.store_var(acc, f_zero);
    b.emit_for_range(c0, c32, c1, |b, d_vec| {
        let idx_a = b.uadd(base_a, d_vec);
        let idx_b = b.uadd(base_b, d_vec);
        let va = b.load_wg_vec4(smem_a, idx_a);
        let vb = b.load_wg_vec4(smem_b, idx_b);
        for c in 0_u32..4 {
            let ca = b.composite_extract(b.f32_t, va, c);
            let cb = b.composite_extract(b.f32_t, vb, c);
            let prod = b.fmul_nc(ca, cb);
            let prev = b.load_var_f32(acc);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc, next);
        }
    });
    b.load_var_f32(acc)
}

/// Emits chunkwise WY `head_dim == 128` Gated DeltaNet prefill shader (`C = 16` tokens/chunk).
///
/// Keeps the `128 × 128` state matrix `S` resident across 4 value rows per workgroup
/// (`local_size = [32, 4, 1]`, 128 threads/WG), stages `K` and `Q` for up to `16` tokens in LDS,
/// builds the division-free lower-triangular cumulative decay `P[i, j]` and strict lower-triangular
/// `A[i, j] = beta[i] * P[i, j] * (k_j · k_i)`, inverts `T = (I + A)^(-1)` in parallel across
/// columns, solves `U = T @ (beta * (V - p_cum * S @ K^T))`, emits all chunk outputs using
/// `G_kq[i, j] = P[i, j] * (k_j · q_i)`, and applies one coalesced state update per chunk.
///
/// LDS budget (`C = 16`, `D = 128`):
/// `smem_k` (`8,192 B`) + `smem_q` (`8,192 B`) + `smem_t` (`1,024 B`) + `smem_a` (`1,024 B`)
/// + `smem_p` (`1,024 B`) + `smem_gates` (`192 B`) + `smem_w` (`256 B`) + `smem_u` (`256 B`)
/// = `20,160 B` (`20,672 B` with `512 B` `wg_reduce` fallback when `!use_subgroup_shuffle`),
/// strictly under the `32 KiB` Adreno LDS limit.
///
/// Bindings: `0` read-write `matrix_state` (`vec4`), `1` read-only `qkv` (`vec4`),
/// `2` read-only `alpha` (`f32`), `3` read-only `beta` (`f32`), `4` read-write `out` (`f32`).
/// Push constants (`5 × u32`): `[v_heads, k_heads, ssm_head, gdn_scale_bits, tokens]`.
/// Dispatch: `(ssm_head / 4, v_heads, 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained chunkwise WY GDN prefill kernel staging K/Q/P/T/A/W/U in <= 20.2 KiB LDS with uniform barriers."
)]
pub fn gdn_wy_chunk_d128_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 5);
    let push_var = push_var.unwrap_or(0);
    let state_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadWrite);
    let qkv_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let alpha_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let beta_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(4, ElemType::F32, AccessMode::ReadWrite);

    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(128));
    let smem_k = b.workgroup_vec4_array(512);
    let smem_q = b.workgroup_vec4_array(512);
    let smem_t = b.workgroup_f32_array(256);
    let smem_a = b.workgroup_f32_array(256);
    let smem_p = b.workgroup_f32_array(256);
    // [0..16]: alpha, [16..32]: beta, [32..48]: cumulative decay p_cum.
    let smem_gates = b.workgroup_f32_array(48);
    let smem_w = b.workgroup_f32_array(64);
    let smem_u = b.workgroup_f32_array(64);

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let sub_lane = b.load_input_component(lid_vec, 0);
    let wy = b.load_input_component(lid_vec, 1);
    let row_tile = b.load_input_component(wid_vec, 0);
    let vh = b.load_input_component(wid_vec, 1);

    let v_heads = b.load_push(push_var, 0);
    let k_heads = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let tokens = b.load_push(push_var, 4);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c5 = b.const_u32(5);
    let c15 = b.const_u32(15);
    let c16 = b.const_u32(GDN_WY_CHUNK_TOKENS);
    let c31 = b.const_u32(31);
    let c32 = b.const_u32(32);
    let c128 = b.const_u32(128);
    let c256 = b.const_u32(256);
    let c512 = b.const_u32(512);

    let row_base = b.umul(row_tile, c4);
    let wg_row_ok = b.u_lt(row_base, head_dim);
    let vh_ok = b.u_lt(vh, v_heads);
    let k_ok = b.u_ne(k_heads, c0);
    let dim_ok = b.u_eq(head_dim, c128);
    let wg0 = b.logical_and(wg_row_ok, vh_ok);
    let wg1 = b.logical_and(k_ok, dim_ok);
    let wg_ok = b.logical_and(wg0, wg1);

    b.emit_if(wg_ok, |b| {
        let f_zero = b.const_f32(0.0);
        let f_one = b.const_f32(1.0);
        let row_reduce_base = b.umul(wy, c32);
        let tid = b.uadd(row_reduce_base, sub_lane);
        let row = b.uadd(row_base, wy);
        let row_u_base = b.ushl(wy, c4);
        let is_sub0 = b.u_eq(sub_lane, c0);

        let q_div = b.udiv(vh, k_heads);
        let q_mul = b.umul(q_div, k_heads);
        let kh = b.usub(vh, q_mul);

        let key_vec_width = b.umul(k_heads, c32);
        let two_key_vec_width = b.umul(c2, key_vec_width);
        let val_vec_width = b.umul(v_heads, c32);
        let channel_vecs = b.uadd(two_key_vec_width, val_vec_width);
        let kh_vec = b.umul(kh, c32);
        let v_head_vec_base = b.umul(vh, c32);
        let val_width = b.umul(v_heads, head_dim);
        let v_head_base = b.umul(vh, head_dim);
        let v_rel = b.uadd(v_head_base, row);
        let v_vec_off = b.ushr(row, c2);
        let v_comp = b.uand(row, c3);

        let head_state_vecs = b.umul(head_dim, c32);
        let state_head_vecs = b.umul(vh, head_state_vecs);
        let state_row_vecs = b.umul(row, c32);
        let state_row_vec_base = b.uadd(state_head_vecs, state_row_vecs);
        let s_vidx_init = b.uadd(state_row_vec_base, sub_lane);

        let s_vars: [u32; 4] = std::array::from_fn(|_| b.local_f32_var());
        let state_v_init = b.load_sb_vec4(state_buf, s_vidx_init);
        for c in 0_u32..4 {
            let ci = usize::try_from(c).unwrap_or(0);
            let sv = b.composite_extract(b.f32_t, state_v_init, c);
            b.store_var(s_vars[ci], sv);
        }

        let dot_var = b.local_f32_var();
        let prod_var = b.local_f32_var();
        let sub_acc_var = b.local_f32_var();

        b.emit_for_range(c0, tokens, c16, |b, tok_base| {
            let rem = b.usub(tokens, tok_base);
            let lt16 = b.u_lt(rem, c16);
            let chunk_len = b.select(b.u32_t, lt16, rem, c16);

            // Step A1: Cooperatively load K[0..L, 0..128] and Q[0..L, 0..128] into LDS.
            b.emit_for_range(tid, c512, c128, |b, qk_idx| {
                let c_tok = b.ushr(qk_idx, c5);
                let d_vec = b.uand(qk_idx, c31);
                let tok_ok = b.u_lt(c_tok, chunk_len);
                b.emit_if(tok_ok, |b| {
                    let g_tok = b.uadd(tok_base, c_tok);
                    let tok_qkv_vec_base = b.umul(g_tok, channel_vecs);
                    let q_vec_base = b.uadd(tok_qkv_vec_base, kh_vec);
                    let k_vec_base = b.uadd(q_vec_base, key_vec_width);
                    let q_vidx = b.uadd(q_vec_base, d_vec);
                    let k_vidx = b.uadd(k_vec_base, d_vec);
                    let qv = b.load_sb_vec4(qkv_buf, q_vidx);
                    let kv = b.load_sb_vec4(qkv_buf, k_vidx);
                    b.store_wg_vec4(smem_q, qk_idx, qv);
                    b.store_wg_vec4(smem_k, qk_idx, kv);
                });
            });

            // Load alpha[0..L] and beta[0..L] into smem_gates[0..16] / [16..32].
            let gate_lane_ok = b.u_lt(tid, chunk_len);
            b.emit_if(gate_lane_ok, |b| {
                let g_tok = b.uadd(tok_base, tid);
                let head_tok_base = b.umul(g_tok, v_heads);
                let gate_idx = b.uadd(head_tok_base, vh);
                let a_val = b.load_sb_f32(alpha_buf, gate_idx);
                let b_val = b.load_sb_f32(beta_buf, gate_idx);
                let beta_slot = b.uadd(tid, c16);
                b.store_wg_f32(smem_gates, tid, a_val);
                b.store_wg_f32(smem_gates, beta_slot, b_val);
            });
            b.workgroup_barrier();

            // Step A2: Build cumulative decay p_cum[i] and lower-triangular P[i, j] (division-free).
            let is_t0 = b.u_eq(tid, c0);
            b.emit_if(is_t0, |b| {
                b.store_var(prod_var, f_one);
                b.emit_for_range(c0, chunk_len, c1, |b, i| {
                    let ai = b.load_wg_f32(smem_gates, i);
                    let prev = b.load_var_f32(prod_var);
                    let next = b.fmul_nc(prev, ai);
                    b.store_var(prod_var, next);
                    let p_slot = b.uadd(i, c32);
                    b.store_wg_f32(smem_gates, p_slot, next);
                });
            });
            b.emit_if(gate_lane_ok, |b| {
                let j = tid;
                let diag_row = b.ushl(j, c4);
                let diag_idx = b.uadd(diag_row, j);
                b.store_wg_f32(smem_p, diag_idx, f_one);
                b.store_var(prod_var, f_one);
                let j_next = b.uadd(j, c1);
                b.emit_for_range(j_next, chunk_len, c1, |b, i| {
                    let ai = b.load_wg_f32(smem_gates, i);
                    let prev = b.load_var_f32(prod_var);
                    let next = b.fmul_nc(prev, ai);
                    b.store_var(prod_var, next);
                    let p_row = b.ushl(i, c4);
                    let p_idx = b.uadd(p_row, j);
                    b.store_wg_f32(smem_p, p_idx, next);
                });
            });
            b.workgroup_barrier();

            // Step A3: Build strictly lower-triangular A[i, j] = beta[i] * P[i, j] * (k_j · k_i).
            b.emit_for_range(tid, c256, c128, |b, pair_idx| {
                let i = b.ushr(pair_idx, c4);
                let j = b.uand(pair_idx, c15);
                let i_ok = b.u_lt(i, chunk_len);
                let j_lt_i = b.u_lt(j, i);
                let active = b.logical_and(i_ok, j_lt_i);
                b.emit_if(active, |b| {
                    let base_i = b.ushl(i, c5);
                    let base_j = b.ushl(j, c5);
                    let kk = emit_lds_vec4_dot_d128(b, smem_k, base_i, smem_k, base_j, c0, c1, c32);
                    let beta_slot = b.uadd(i, c16);
                    let beta_i = b.load_wg_f32(smem_gates, beta_slot);
                    let p_ij = b.load_wg_f32(smem_p, pair_idx);
                    let bp = b.fmul_nc(beta_i, p_ij);
                    let a_ij = b.fmul_nc(bp, kk);
                    b.store_wg_f32(smem_a, pair_idx, a_ij);
                });
            });
            b.workgroup_barrier();

            // Step A4: Invert unit lower-triangular T = (I + A)^(-1) column-by-column in parallel.
            b.emit_if(gate_lane_ok, |b| {
                let j = tid;
                let diag_row = b.ushl(j, c4);
                let diag_idx = b.uadd(diag_row, j);
                b.store_wg_f32(smem_t, diag_idx, f_one);
                let j_next = b.uadd(j, c1);
                b.emit_for_range(j_next, chunk_len, c1, |b, i| {
                    let i_row = b.ushl(i, c4);
                    b.store_var(sub_acc_var, f_zero);
                    b.emit_for_range(j, i, c1, |b, m| {
                        let a_idx = b.uadd(i_row, m);
                        let m_row = b.ushl(m, c4);
                        let t_idx = b.uadd(m_row, j);
                        let a_im = b.load_wg_f32(smem_a, a_idx);
                        let t_mj = b.load_wg_f32(smem_t, t_idx);
                        let prev = b.load_var_f32(sub_acc_var);
                        let next = b.fma(a_im, t_mj, prev);
                        b.store_var(sub_acc_var, next);
                    });
                    let sum = b.load_var_f32(sub_acc_var);
                    let neg_sum = b.fsub_nc(f_zero, sum);
                    let out_idx = b.uadd(i_row, j);
                    b.store_wg_f32(smem_t, out_idx, neg_sum);
                });
            });
            b.workgroup_barrier();

            // Step A5: Reuse smem_a for G_kq[i, j] = P[i, j] * (k_j · q_i) for 0 <= j <= i < L.
            b.emit_for_range(tid, c256, c128, |b, pair_idx| {
                let i = b.ushr(pair_idx, c4);
                let j = b.uand(pair_idx, c15);
                let i_ok = b.u_lt(i, chunk_len);
                let j_le_i = b.u_lt(j, b.uadd(i, c1));
                let active = b.logical_and(i_ok, j_le_i);
                b.emit_if(active, |b| {
                    let base_q = b.ushl(i, c5);
                    let base_k = b.ushl(j, c5);
                    let kq = emit_lds_vec4_dot_d128(b, smem_q, base_q, smem_k, base_k, c0, c1, c32);
                    let p_ij = b.load_wg_f32(smem_p, pair_idx);
                    let g_ij = b.fmul_nc(p_ij, kq);
                    b.store_wg_f32(smem_a, pair_idx, g_ij);
                });
            });
            b.workgroup_barrier();

            // Step B1: Compute W[i] = beta[i] * (v[i, r] - p_cum[i] * (S_init · k[i])) per row.
            b.emit_for_range(c0, chunk_len, c1, |b, i| {
                let k_row_base = b.ushl(i, c5);
                let k_smem_idx = b.uadd(k_row_base, sub_lane);
                let key_v = b.load_wg_vec4(smem_k, k_smem_idx);
                b.store_var(dot_var, f_zero);
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let sv = b.load_var_f32(s_vars[ci]);
                    let kc = b.composite_extract(b.f32_t, key_v, c);
                    let prod = b.fmul_nc(sv, kc);
                    let prev = b.load_var_f32(dot_var);
                    let next = b.fadd_nc(prev, prod);
                    b.store_var(dot_var, next);
                }
                let partial = b.load_var_f32(dot_var);
                let sk_i = emit_gdn_2row_reduce_32(
                    b,
                    wg_reduce,
                    tid,
                    sub_lane,
                    row_reduce_base,
                    partial,
                );
                b.emit_if(is_sub0, |b| {
                    let g_tok = b.uadd(tok_base, i);
                    let tok_qkv_vec_base = b.umul(g_tok, channel_vecs);
                    let v_tok_base = b.uadd(tok_qkv_vec_base, two_key_vec_width);
                    let v_head_tok = b.uadd(v_tok_base, v_head_vec_base);
                    let v_vec_idx = b.uadd(v_head_tok, v_vec_off);
                    let v_vec = b.load_sb_vec4(qkv_buf, v_vec_idx);
                    let v_comps = [0_u32, 1, 2, 3].map(|c| b.composite_extract(b.f32_t, v_vec, c));
                    let v_val = select_four_f32(b, v_comp, v_comps);
                    let p_slot = b.uadd(i, c32);
                    let p_cum_i = b.load_wg_f32(smem_gates, p_slot);
                    let beta_slot = b.uadd(i, c16);
                    let beta_i = b.load_wg_f32(smem_gates, beta_slot);
                    let pred = b.fmul_nc(p_cum_i, sk_i);
                    let err = b.fsub_nc(v_val, pred);
                    let w_i = b.fmul_nc(beta_i, err);
                    let w_idx = b.uadd(row_u_base, i);
                    b.store_wg_f32(smem_w, w_idx, w_i);
                });
            });
            b.workgroup_barrier();

            // Step B2: Solve U = T @ W in parallel across lanes 0..chunk_len for each row wy.
            let sub_ok = b.u_lt(sub_lane, chunk_len);
            b.emit_if(sub_ok, |b| {
                let i = sub_lane;
                let i_row = b.ushl(i, c4);
                let i_end = b.uadd(i, c1);
                b.store_var(sub_acc_var, f_zero);
                b.emit_for_range(c0, i_end, c1, |b, j| {
                    let t_idx = b.uadd(i_row, j);
                    let w_idx = b.uadd(row_u_base, j);
                    let t_ij = b.load_wg_f32(smem_t, t_idx);
                    let w_j = b.load_wg_f32(smem_w, w_idx);
                    let prev = b.load_var_f32(sub_acc_var);
                    let next = b.fma(t_ij, w_j, prev);
                    b.store_var(sub_acc_var, next);
                });
                let u_i = b.load_var_f32(sub_acc_var);
                let u_idx = b.uadd(row_u_base, i);
                b.store_wg_f32(smem_u, u_idx, u_i);
            });
            b.workgroup_barrier();

            // Step C: o_i = scale * (p_cum[i] * (S_init · q_i) + sum G_kq[i, j] * U[j]).
            b.emit_for_range(c0, chunk_len, c1, |b, i| {
                let q_row_base = b.ushl(i, c5);
                let q_smem_idx = b.uadd(q_row_base, sub_lane);
                let q_vec = b.load_wg_vec4(smem_q, q_smem_idx);
                b.store_var(dot_var, f_zero);
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let sv = b.load_var_f32(s_vars[ci]);
                    let qc = b.composite_extract(b.f32_t, q_vec, c);
                    let prod = b.fmul_nc(sv, qc);
                    let prev = b.load_var_f32(dot_var);
                    let next = b.fadd_nc(prev, prod);
                    b.store_var(dot_var, next);
                }
                let partial = b.load_var_f32(dot_var);
                let sq_i = emit_gdn_2row_reduce_32(
                    b,
                    wg_reduce,
                    tid,
                    sub_lane,
                    row_reduce_base,
                    partial,
                );
                b.emit_if(is_sub0, |b| {
                    let p_slot = b.uadd(i, c32);
                    let p_cum_i = b.load_wg_f32(smem_gates, p_slot);
                    let base_out = b.fmul_nc(p_cum_i, sq_i);
                    b.store_var(sub_acc_var, base_out);
                    let i_row = b.ushl(i, c4);
                    let i_end = b.uadd(i, c1);
                    b.emit_for_range(c0, i_end, c1, |b, j| {
                        let g_idx = b.uadd(i_row, j);
                        let u_idx = b.uadd(row_u_base, j);
                        let g_ij = b.load_wg_f32(smem_a, g_idx);
                        let u_j = b.load_wg_f32(smem_u, u_idx);
                        let prev = b.load_var_f32(sub_acc_var);
                        let next = b.fma(g_ij, u_j, prev);
                        b.store_var(sub_acc_var, next);
                    });
                    let total = b.load_var_f32(sub_acc_var);
                    let out_val = b.fmul_nc(total, scale);
                    let g_tok = b.uadd(tok_base, i);
                    let tok_val_base = b.umul(g_tok, val_width);
                    let out_idx = b.uadd(tok_val_base, v_rel);
                    b.store_sb_f32(out_buf, out_idx, out_val);
                });
            });

            // Step D: Coalesced chunk update S = p_cum[L-1]*S + sum P[L-1,j]*U[j]*K[j].
            let last_i = b.usub(chunk_len, c1);
            let p_end_slot = b.uadd(last_i, c32);
            let p_end = b.load_wg_f32(smem_gates, p_end_slot);
            for &sv in &s_vars {
                let s_old = b.load_var_f32(sv);
                let s_dec = b.fmul_nc(s_old, p_end);
                b.store_var(sv, s_dec);
            }
            let last_p_row = b.ushl(last_i, c4);
            b.emit_for_range(c0, chunk_len, c1, |b, j| {
                let p_idx = b.uadd(last_p_row, j);
                let u_idx = b.uadd(row_u_base, j);
                let p_last_j = b.load_wg_f32(smem_p, p_idx);
                let u_j = b.load_wg_f32(smem_u, u_idx);
                let coeff = b.fmul_nc(p_last_j, u_j);
                let k_row_base = b.ushl(j, c5);
                let k_smem_idx = b.uadd(k_row_base, sub_lane);
                let key_v = b.load_wg_vec4(smem_k, k_smem_idx);
                for c in 0_u32..4 {
                    let ci = usize::try_from(c).unwrap_or(0);
                    let kc = b.composite_extract(b.f32_t, key_v, c);
                    let s_cur = b.load_var_f32(s_vars[ci]);
                    let s_new = b.fma(coeff, kc, s_cur);
                    b.store_var(s_vars[ci], s_new);
                }
            });

            b.workgroup_barrier();
        });

        let vec_vals = [
            b.load_var_f32(s_vars[0]),
            b.load_var_f32(s_vars[1]),
            b.load_var_f32(s_vars[2]),
            b.load_var_f32(s_vars[3]),
        ];
        let s_vec = b.composite_construct(b.vec4f32_t, &vec_vals);
        b.store_sb_vec4(state_buf, s_vidx_init, s_vec);
    });

    b.finish_with_local_size([32, 4, 1])
}

fn emit_gdn_gates_body(
    b: &mut ShaderBuilder,
    alpha_buf: u32,
    beta_buf: u32,
    bias_buf: u32,
    ssm_a_buf: u32,
    gate_idx: u32,
    param_idx: u32,
) {
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let c_20 = b.const_f32(20.0);

    let beta_raw = b.load_sb_f32(beta_buf, gate_idx);
    let neg_beta = b.fsub_nc(f_zero, beta_raw);
    let exp_neg_beta = b.f_exp(neg_beta);
    let beta_denom = b.fadd_nc(f_one, exp_neg_beta);
    let beta_sig = b.fdiv(f_one, beta_denom);
    b.store_sb_f32(beta_buf, gate_idx, beta_sig);

    let alpha = b.load_sb_f32(alpha_buf, gate_idx);
    let bias = b.load_sb_f32(bias_buf, param_idx);
    let decay_w = b.load_sb_f32(ssm_a_buf, param_idx);

    let is_zero_w = b.f_eq(decay_w, f_zero);
    b.emit_if_else(
        is_zero_w,
        |b| {
            b.store_sb_f32(alpha_buf, gate_idx, f_one);
        },
        |b| {
            let linear = b.fadd_nc(alpha, bias);
            let is_large = b.f_gt(linear, c_20);
            b.emit_if_else(
                is_large,
                |b| {
                    let prod = b.fmul_nc(linear, decay_w);
                    let d = b.f_exp(prod);
                    b.store_sb_f32(alpha_buf, gate_idx, d);
                },
                |b| {
                    let e_lin = b.f_exp(linear);
                    let one_plus = b.fadd_nc(f_one, e_lin);
                    let sp = b.f_log(one_plus);
                    let prod = b.fmul_nc(sp, decay_w);
                    let d = b.f_exp(prod);
                    b.store_sb_f32(alpha_buf, gate_idx, d);
                },
            );
        },
    );
}

/// Emits GDN scalar decay/beta gate preparation SPIR-V 1.6 words (`alpha -> decay`, `beta -> sigmoid(beta)`).
///
/// Bindings: `0` read-write `alpha_inout` (`f32`), `1` read-write `beta_inout` (`f32`),
/// `2` read-only `time_bias` (`f32`), `3` read-only `ssm_a` (`f32`).
/// Push constants (`1 × u32`): `[num_v_heads]`. Dispatch: `(num_v_heads.div_ceil(64), 1, 1)`.
#[must_use]
pub fn gdn_gates_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let alpha_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let beta_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let bias_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let ssm_a_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let h = b.load_input_component(gid, 0);
    let num_v_heads = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(h, num_v_heads);
    b.emit_if(in_bounds, |b| {
        emit_gdn_gates_body(b, alpha_buf, beta_buf, bias_buf, ssm_a_buf, h, h);
    });

    b.finish()
}

/// Emits batched multi-token GDN scalar decay/beta gate preparation SPIR-V 1.6 words (`[tokens, num_v_heads]`).
///
/// Bindings: `0` read-write `alpha_inout` (`f32`), `1` read-write `beta_inout` (`f32`),
/// `2` read-only `time_bias` (`f32`), `3` read-only `ssm_a` (`f32`).
/// Push constants (`2 × u32`): `[num_v_heads, tokens]`.
/// Dispatch: `(num_v_heads.div_ceil(64), tokens, 1)`.
#[must_use]
pub fn gdn_gates_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let alpha_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let beta_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let bias_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);
    let ssm_a_buf = b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let h = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let num_v_heads = b.load_push(push_var, 0);
    let tokens = b.load_push(push_var, 1);

    let h_ok = b.u_lt(h, num_v_heads);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(h_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let tok_base = b.umul(tok, num_v_heads);
        let gate_idx = b.uadd(tok_base, h);
        emit_gdn_gates_body(b, alpha_buf, beta_buf, bias_buf, ssm_a_buf, gate_idx, h);
    });

    b.finish()
}

/// Emits interleaved Q+Gate deinterleaving SPIR-V 1.6 words (`[heads, 2, head_dim] -> q, gate`).
///
/// Bindings: `0` read-only `q_gate_in` (`f32`), `1` writable `q_out` (`f32`), `2` writable `gate_out` (`f32`).
/// Push constants (`2 × u32`): `[num_heads, head_dim]`. Dispatch: `((num_heads * head_dim).div_ceil(64), 1, 1)`.
#[must_use]
pub fn deinterleave_q_gate_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let q_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let gate_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let num_heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let total = b.umul(num_heads, head_dim);
    let hd_ok = b.u_ne(head_dim, c0);
    let idx_ok = b.u_lt(idx, total);
    let in_bounds = b.logical_and(idx_ok, hd_ok);

    b.emit_if(in_bounds, |b| {
        let h = b.udiv(idx, head_dim);
        let h_dim = b.umul(h, head_dim);
        let d = b.usub(idx, h_dim);
        let two_dim = b.umul(c2, head_dim);
        let q_head_off = b.umul(h, two_dim);
        let g_head_off = b.uadd(q_head_off, head_dim);
        let q_src = b.uadd(q_head_off, d);
        let g_src = b.uadd(g_head_off, d);
        let q_val = b.load_sb_f32(in_buf, q_src);
        let g_val = b.load_sb_f32(in_buf, g_src);
        b.store_sb_f32(q_buf, idx, q_val);
        b.store_sb_f32(gate_buf, idx, g_val);
    });

    b.finish()
}

/// Emits batched multi-token Q+Gate deinterleaving SPIR-V 1.6 words (`[tokens, heads, 2, head_dim] -> q, gate`).
///
/// Bindings: `0` read-only `q_gate_in` (`f32`), `1` writable `q_out` (`f32`), `2` writable `gate_out` (`f32`).
/// Push constants (`3 × u32`): `[num_heads, head_dim, tokens]`.
/// Dispatch: `((num_heads * head_dim).div_ceil(64), tokens, 1)`.
#[must_use]
pub fn deinterleave_q_gate_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let q_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let gate_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let num_heads = b.load_push(push_var, 0);
    let head_dim = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let q_width = b.umul(num_heads, head_dim);
    let hd_ok = b.u_ne(head_dim, c0);
    let idx_ok = b.u_lt(idx, q_width);
    let tok_ok = b.u_lt(tok, tokens);
    let idx_hd_ok = b.logical_and(idx_ok, hd_ok);
    let in_bounds = b.logical_and(idx_hd_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let h = b.udiv(idx, head_dim);
        let h_dim = b.umul(h, head_dim);
        let d = b.usub(idx, h_dim);
        let two_dim = b.umul(c2, head_dim);
        let two_q = b.umul(c2, q_width);
        let src_tok_base = b.umul(tok, two_q);
        let q_head_off = b.umul(h, two_dim);
        let q_tok_head = b.uadd(src_tok_base, q_head_off);
        let q_src = b.uadd(q_tok_head, d);
        let g_src = b.uadd(q_src, head_dim);
        let dst_tok_base = b.umul(tok, q_width);
        let dst_idx = b.uadd(dst_tok_base, idx);
        let q_val = b.load_sb_f32(in_buf, q_src);
        let g_val = b.load_sb_f32(in_buf, g_src);
        b.store_sb_f32(q_buf, dst_idx, q_val);
        b.store_sb_f32(gate_buf, dst_idx, g_val);
    });

    b.finish()
}

/// Emits in-place IEEE binary16 value rounding SPIR-V 1.6 words (`v = half_to_float(float_to_half(v))`).
///
/// Bindings: `0` read-write `vec_inout` (`f32`). Push constants (`1 × u32`): `[len]`.
#[must_use]
pub fn round_f16_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let vec_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let len = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(idx, len);
    b.emit_if(in_bounds, |b| {
        let v = b.load_sb_f32(vec_buf, idx);
        let r = b.round_f16(v);
        b.store_sb_f32(vec_buf, idx, r);
    });

    b.finish()
}

/// Emits GPU F32 KV cache token append SPIR-V 1.6 words (`cache[pos * kv_width + i] = cur[i]`).
///
/// Bindings: `0` read-only `cur` (`f32`), `1` writable `cache` (`f32`).
/// Push constants (`2 × u32`): `[kv_width, pos]`. Dispatch: `(kv_width.div_ceil(64), 1, 1)`.
#[must_use]
pub fn kv_append_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let cur_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let cache_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let kv_width = b.load_push(push_var, 0);
    let pos = b.load_push(push_var, 1);

    let in_bounds = b.u_lt(idx, kv_width);
    b.emit_if(in_bounds, |b| {
        let base = b.umul(pos, kv_width);
        let dst = b.uadd(base, idx);
        let v = b.load_sb_f32(cur_buf, idx);
        b.store_sb_f32(cache_buf, dst, v);
    });

    b.finish()
}

/// Emits batched multi-token GPU F32 KV cache append SPIR-V 1.6 words (`[tokens, kv_width]`).
///
/// Bindings: `0` read-only `cur` (`f32`), `1` writable `cache` (`f32`).
/// Push constants (`3 × u32`): `[kv_width, start_pos, tokens]`.
/// Dispatch: `(kv_width.div_ceil(64), tokens, 1)`.
#[must_use]
pub fn kv_append_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let cur_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let cache_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let kv_width = b.load_push(push_var, 0);
    let start_pos = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let idx_ok = b.u_lt(idx, kv_width);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(idx_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let src_base = b.umul(tok, kv_width);
        let src = b.uadd(src_base, idx);
        let dst_pos = b.uadd(start_pos, tok);
        let dst_base = b.umul(dst_pos, kv_width);
        let dst = b.uadd(dst_base, idx);
        let v = b.load_sb_f32(cur_buf, src);
        b.store_sb_f32(cache_buf, dst, v);
    });

    b.finish()
}

fn emit_kv_append_f16_pair(
    b: &mut ShaderBuilder,
    cur_buf: u32,
    cache_buf: u32,
    src_base: u32,
    dst_pos: u32,
    half_width: u32,
    pair_idx: u32,
) {
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c16 = b.const_u32(16);
    let pair_off = b.umul(pair_idx, c2);
    let e0 = b.uadd(src_base, pair_off);
    let e1 = b.uadd(e0, c1);
    let v0 = b.load_sb_f32(cur_buf, e0);
    let v1 = b.load_sb_f32(cur_buf, e1);
    let h0 = b.round_f16_bits(v0);
    let h1 = b.round_f16_bits(v1);
    let hi_shifted = b.ushl(h1, c16);
    let packed = b.uor(h0, hi_shifted);
    let dst_base = b.umul(dst_pos, half_width);
    let dst = b.uadd(dst_base, pair_idx);
    b.store_sb_u32(cache_buf, dst, packed);
}

/// Emits GPU packed-FP16 KV cache token append SPIR-V 1.6 words (`cache_u32[pos * (kv_width/2) + p]`).
///
/// Bindings: `0` read-only `cur` (`f32`, even `kv_width`), `1` writable `cache_u32` (`u32`),
/// `2` read-only `decode_params` (`u32[4]`).
/// Push constants (`3 × u32`): `[kv_width, pos, use_decode_params]`.
/// Dispatch: `((kv_width / 2).div_ceil(64), 1, 1)`.
#[must_use]
pub fn kv_append_f16() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let cur_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let cache_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);
    let params_buf = b.storage_buffer(2, ElemType::U32, AccessMode::ReadOnly);

    let gid = b.global_invocation_id();
    let pair_idx = b.load_input_component(gid, 0);
    let kv_width = b.load_push(push_var, 0);
    let push_pos = b.load_push(push_var, 1);
    let use_decode_params = b.load_push(push_var, 2);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let half_width = b.ushr(kv_width, c1);
    let use_dp = b.u_ne(use_decode_params, c0);
    let dp_pos = b.load_sb_u32(params_buf, c0);
    let pos = b.select(b.u32_t, use_dp, dp_pos, push_pos);

    let in_bounds = b.u_lt(pair_idx, half_width);
    b.emit_if(in_bounds, |b| {
        emit_kv_append_f16_pair(b, cur_buf, cache_buf, c0, pos, half_width, pair_idx);
    });

    b.finish()
}

/// Emits batched multi-token GPU packed-FP16 KV cache append SPIR-V 1.6 words (`[tokens, kv_width]`).
///
/// Bindings: `0` read-only `cur` (`f32`, even `kv_width`), `1` writable `cache_u32` (`u32`).
/// Push constants (`3 × u32`): `[kv_width, start_pos, tokens]`.
/// Dispatch: `((kv_width / 2).div_ceil(64), tokens, 1)`.
#[must_use]
pub fn kv_append_batched_f16() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let cur_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let cache_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let pair_idx = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let kv_width = b.load_push(push_var, 0);
    let start_pos = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c1 = b.const_u32(1);
    let half_width = b.ushr(kv_width, c1);

    let pair_ok = b.u_lt(pair_idx, half_width);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(pair_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let src_base = b.umul(tok, kv_width);
        let dst_pos = b.uadd(start_pos, tok);
        emit_kv_append_f16_pair(
            b, cur_buf, cache_buf, src_base, dst_pos, half_width, pair_idx,
        );
    });

    b.finish()
}

const VOCAB_ARGMAX_WG_X: u32 = 256;

fn emit_argmax_ordered_bits(b: &mut ShaderBuilder, bits: u32) -> u32 {
    // Integer ordering preserves subnormals even when the GPU flushes FP32 operands.
    // In this mapping both signed zeros have the same key.
    let sign = b.const_u32(0x8000_0000);
    let zero = b.const_u32(0);
    let negative = b.u_ge(bits, sign);
    let reversed = b.usub(zero, bits);
    let positive = b.uor(bits, sign);
    b.select(b.u32_t, negative, reversed, positive)
}

fn emit_argmax_pair_merge(
    b: &mut ShaderBuilder,
    cur_val: u32,
    cur_idx: u32,
    cur_nf: u32,
    cand_val: u32,
    cand_idx: u32,
    cand_nf: u32,
) -> (u32, u32, u32) {
    let current = emit_argmax_ordered_bits(b, cur_val);
    let candidate = emit_argmax_ordered_bits(b, cand_val);
    let gt = b.u_lt(current, candidate);
    let eq = b.u_eq(current, candidate);
    let idx_lt = b.u_lt(cand_idx, cur_idx);
    let tie_win = b.logical_and(eq, idx_lt);
    let take_cand = b.logical_or(gt, tie_win);
    let next_val = b.select(b.u32_t, take_cand, cand_val, cur_val);
    let next_idx = b.select(b.u32_t, take_cand, cand_idx, cur_idx);
    let next_nf = b.uor(cur_nf, cand_nf);
    (next_val, next_idx, next_nf)
}

fn emit_argmax_wg256_store(
    b: &mut ShaderBuilder,
    out_buf: u32,
    wg_idx: u32,
    lid: u32,
    init_val: u32,
    init_idx: u32,
    init_nf: u32,
) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);

    if b.uses_subgroup_shuffle() {
        let smem_val = b.workgroup_u32_array(4);
        let smem_idx = b.workgroup_u32_array(4);
        let smem_nf = b.workgroup_u32_array(4);
        let c6 = b.const_u32(6);
        let c63 = b.const_u32(63);

        let mut cur_val = init_val;
        let mut cur_idx = init_idx;
        let mut cur_nf = init_nf;
        for mask in [32_u32, 16, 8, 4, 2, 1] {
            let other_val = b.subgroup_shuffle_xor(b.u32_t, cur_val, mask);
            let other_idx = b.subgroup_shuffle_xor(b.u32_t, cur_idx, mask);
            let other_nf = b.subgroup_shuffle_xor(b.u32_t, cur_nf, mask);
            (cur_val, cur_idx, cur_nf) =
                emit_argmax_pair_merge(b, cur_val, cur_idx, cur_nf, other_val, other_idx, other_nf);
        }
        let lane = b.uand(lid, c63);
        let wave = b.ushr(lid, c6);
        let is_lane0 = b.u_eq(lane, c0);
        b.emit_if(is_lane0, |b| {
            b.store_wg_u32(smem_val, wave, cur_val);
            b.store_wg_u32(smem_idx, wave, cur_idx);
            b.store_wg_u32(smem_nf, wave, cur_nf);
        });
        b.workgroup_barrier();

        let is_t0 = b.u_eq(lid, c0);
        b.emit_if(is_t0, |b| {
            let mut wave_val = b.load_wg_u32(smem_val, c0);
            let mut wave_idx = b.load_wg_u32(smem_idx, c0);
            let mut wave_nf = b.load_wg_u32(smem_nf, c0);
            for w in 1_u32..4 {
                let wc = b.const_u32(w);
                let cv = b.load_wg_u32(smem_val, wc);
                let ci = b.load_wg_u32(smem_idx, wc);
                let cn = b.load_wg_u32(smem_nf, wc);
                (wave_val, wave_idx, wave_nf) =
                    emit_argmax_pair_merge(b, wave_val, wave_idx, wave_nf, cv, ci, cn);
            }
            let out_base = b.umul(wg_idx, c3);
            let out_i = b.uadd(out_base, c1);
            let out_n = b.uadd(out_base, c2);
            b.store_sb_u32(out_buf, out_base, wave_val);
            b.store_sb_u32(out_buf, out_i, wave_idx);
            b.store_sb_u32(out_buf, out_n, wave_nf);
        });
    } else {
        let smem_val = b.workgroup_u32_array(VOCAB_ARGMAX_WG_X);
        let smem_idx = b.workgroup_u32_array(VOCAB_ARGMAX_WG_X);
        let smem_nf = b.workgroup_u32_array(VOCAB_ARGMAX_WG_X);
        b.store_wg_u32(smem_val, lid, init_val);
        b.store_wg_u32(smem_idx, lid, init_idx);
        b.store_wg_u32(smem_nf, lid, init_nf);
        b.workgroup_barrier();

        for stride in [128_u32, 64, 32, 16, 8, 4, 2, 1] {
            let sc = b.const_u32(stride);
            let active = b.u_lt(lid, sc);
            b.emit_if(active, |b| {
                let other = b.uadd(lid, sc);
                let v0 = b.load_wg_u32(smem_val, lid);
                let i0 = b.load_wg_u32(smem_idx, lid);
                let n0 = b.load_wg_u32(smem_nf, lid);
                let v1 = b.load_wg_u32(smem_val, other);
                let i1 = b.load_wg_u32(smem_idx, other);
                let n1 = b.load_wg_u32(smem_nf, other);
                let (nv, ni, nn) = emit_argmax_pair_merge(b, v0, i0, n0, v1, i1, n1);
                b.store_wg_u32(smem_val, lid, nv);
                b.store_wg_u32(smem_idx, lid, ni);
                b.store_wg_u32(smem_nf, lid, nn);
            });
            b.workgroup_barrier();
        }
        let is_t0 = b.u_eq(lid, c0);
        b.emit_if(is_t0, |b| {
            let fv = b.load_wg_u32(smem_val, c0);
            let fi = b.load_wg_u32(smem_idx, c0);
            let fnf = b.load_wg_u32(smem_nf, c0);
            let out_base = b.umul(wg_idx, c3);
            let out_i = b.uadd(out_base, c1);
            let out_n = b.uadd(out_base, c2);
            b.store_sb_u32(out_buf, out_base, fv);
            b.store_sb_u32(out_buf, out_i, fi);
            b.store_sb_u32(out_buf, out_n, fnf);
        });
    }
}

/// Emits stage-1 GPU vocabulary `argmax` + IEEE-754 non-finite detection SPIR-V 1.6 words.
///
/// Reduces groups of `256` logits into `[max_val_bits, best_idx, non_finite_flag]` triplets with
/// lowest-index tie-breaking matching `sampling::greedy`.
/// Bindings: `0` read-only `logits_bits` (`u32`), `1` writable `partials` (`u32`).
/// Push constants (`1 × u32`): `[vocab]`. Dispatch: `(vocab.div_ceil(256), 1, 1)`.
#[must_use]
pub fn vocab_argmax_stage1() -> Vec<u32> {
    vocab_argmax_stage1_with_subgroup(false)
}

/// Emits stage-1 GPU vocabulary `argmax` + non-finite detection with optional wave64 subgroup shuffle.
#[must_use]
pub fn vocab_argmax_stage1_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 1);
    let push_var = push_var.unwrap_or(0);
    let logits_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let partials_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);

    let gid_vec = b.global_invocation_id();
    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let gid = b.load_input_component(gid_vec, 0);
    let lid = b.load_input_component(lid_vec, 0);
    let wid = b.load_input_component(wid_vec, 0);
    let vocab = b.load_push(push_var, 0);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let exp_mask = b.const_u32(0x7F80_0000);
    let neg_inf_bits = b.const_u32(0xFF80_0000);
    let sentinel_idx = b.const_u32(u32::MAX);

    let val_var = b.local_u32_var();
    let idx_var = b.local_u32_var();
    let nf_var = b.local_u32_var();
    b.store_var(val_var, neg_inf_bits);
    b.store_var(idx_var, sentinel_idx);
    b.store_var(nf_var, c0);

    let in_bounds = b.u_lt(gid, vocab);
    b.emit_if(in_bounds, |b| {
        let raw_bits = b.load_sb_u32(logits_buf, gid);
        let exp_bits = b.uand(raw_bits, exp_mask);
        let is_nf = b.u_eq(exp_bits, exp_mask);
        let nf_u32 = b.select(b.u32_t, is_nf, c1, c0);
        b.store_var(val_var, raw_bits);
        b.store_var(idx_var, gid);
        b.store_var(nf_var, nf_u32);
    });

    let init_val = b.load_var_u32(val_var);
    let init_idx = b.load_var_u32(idx_var);
    let init_nf = b.load_var_u32(nf_var);
    emit_argmax_wg256_store(&mut b, partials_buf, wid, lid, init_val, init_idx, init_nf);

    b.finish_with_local_size([VOCAB_ARGMAX_WG_X, 1, 1])
}

/// Emits stage-2 GPU vocabulary `argmax` + IEEE-754 non-finite reduction SPIR-V 1.6 words.
///
/// Reduces `num_partials` `[max_val_bits, best_idx, non_finite_flag]` triplets into a single
/// 12-byte `[max_val_bits, best_token_u32, non_finite_flag]` result.
/// Bindings: `0` read-only `partials` (`u32`), `1` writable `result_out` (`u32`).
/// Push constants (`1 × u32`): `[num_partials]`. Dispatch: `(1, 1, 1)`.
#[must_use]
pub fn vocab_argmax_stage2() -> Vec<u32> {
    vocab_argmax_stage2_with_subgroup(false)
}

/// Emits stage-2 GPU vocabulary `argmax` + non-finite reduction with optional wave64 subgroup shuffle.
#[must_use]
pub fn vocab_argmax_stage2_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 1);
    let push_var = push_var.unwrap_or(0);
    let partials_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);

    let lid_vec = b.local_invocation_id();
    let lid = b.load_input_component(lid_vec, 0);
    let num_partials = b.load_push(push_var, 0);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c256 = b.const_u32(VOCAB_ARGMAX_WG_X);
    let neg_inf_bits = b.const_u32(0xFF80_0000);
    let sentinel_idx = b.const_u32(u32::MAX);

    let val_var = b.local_u32_var();
    let idx_var = b.local_u32_var();
    let nf_var = b.local_u32_var();
    b.store_var(val_var, neg_inf_bits);
    b.store_var(idx_var, sentinel_idx);
    b.store_var(nf_var, c0);

    b.emit_for_range(lid, num_partials, c256, |b, p| {
        let p_base = b.umul(p, c3);
        let p_i = b.uadd(p_base, c1);
        let p_n = b.uadd(p_base, c2);
        let cv = b.load_sb_u32(partials_buf, p_base);
        let ci = b.load_sb_u32(partials_buf, p_i);
        let cn = b.load_sb_u32(partials_buf, p_n);
        let pv = b.load_var_u32(val_var);
        let pi = b.load_var_u32(idx_var);
        let pn = b.load_var_u32(nf_var);
        let (nv, ni, nn) = emit_argmax_pair_merge(b, pv, pi, pn, cv, ci, cn);
        b.store_var(val_var, nv);
        b.store_var(idx_var, ni);
        b.store_var(nf_var, nn);
    });

    let init_val = b.load_var_u32(val_var);
    let init_idx = b.load_var_u32(idx_var);
    let init_nf = b.load_var_u32(nf_var);
    emit_argmax_wg256_store(&mut b, out_buf, c0, lid, init_val, init_idx, init_nf);

    b.finish_with_local_size([VOCAB_ARGMAX_WG_X, 1, 1])
}

fn emit_vocab_sort_key(b: &mut ShaderBuilder, bits: u32, id: u32) -> u32 {
    let finite_order = emit_argmax_ordered_bits(b, bits);
    let exp_mask = b.const_u32(0x7f80_0000);
    let exponent = b.uand(bits, exp_mask);
    let nonfinite = b.u_eq(exponent, exp_mask);
    let sentinel = b.const_u32(u32::MAX);
    let valid = b.select(b.u32_t, nonfinite, sentinel, finite_order);
    let padded = b.u_eq(id, sentinel);
    let zero = b.const_u32(0);
    // A nonfinite entry outranks all finite entries, so any nonfinite input
    // survives every merge and fails final readback validation.
    b.select(b.u32_t, padded, zero, valid)
}

fn emit_vocab_sort_network(b: &mut ShaderBuilder, lane: u32, values: u32, ids: u32) {
    let zero = b.const_u32(0);
    for width in [2_u32, 4, 8, 16, 32, 64, 128, VOCAB_ARGMAX_WG_X] {
        let width_arg = b.const_u32(width);
        let direction = b.uand(lane, width_arg);
        let best_first = b.u_eq(direction, zero);
        let mut distance = width / 2;
        while distance > 0 {
            let offset = b.const_u32(distance);
            let pair_side = b.uand(lane, offset);
            let owns_pair = b.u_eq(pair_side, zero);
            b.emit_if(owns_pair, |b| {
                let partner = b.uxor(lane, offset);
                let left_bits = b.load_wg_u32(values, lane);
                let right_bits = b.load_wg_u32(values, partner);
                let left_id = b.load_wg_u32(ids, lane);
                let right_id = b.load_wg_u32(ids, partner);
                let left = emit_vocab_sort_key(b, left_bits, left_id);
                let right = emit_vocab_sort_key(b, right_bits, right_id);
                let equal = b.u_eq(left, right);
                let right_id_first = b.u_lt(right_id, left_id);
                let right_tie = b.logical_and(equal, right_id_first);
                let right_larger = b.u_lt(left, right);
                let right_better = b.logical_or(right_larger, right_tie);
                let left_id_first = b.u_lt(left_id, right_id);
                let left_tie = b.logical_and(equal, left_id_first);
                let left_larger = b.u_lt(right, left);
                let left_better = b.logical_or(left_larger, left_tie);
                let swap = b.select(b.bool_t, best_first, right_better, left_better);
                b.emit_if(swap, |b| {
                    b.store_wg_u32(values, lane, right_bits);
                    b.store_wg_u32(ids, lane, right_id);
                    b.store_wg_u32(values, partner, left_bits);
                    b.store_wg_u32(ids, partner, left_id);
                });
            });
            b.workgroup_barrier();
            distance /= 2;
        }
    }
}

fn emit_vocab_sort_network_subgroup(
    b: &mut ShaderBuilder,
    lane: u32,
    val_var: u32,
    id_var: u32,
    values: u32,
    ids: u32,
) {
    let zero = b.const_u32(0);
    for width in [2_u32, 4, 8, 16, 32, 64, 128, VOCAB_ARGMAX_WG_X] {
        let width_arg = b.const_u32(width);
        let direction = b.uand(lane, width_arg);
        let best_first = b.u_eq(direction, zero);
        let mut distance = width / 2;
        while distance > 0 {
            let offset = b.const_u32(distance);
            let pair_side = b.uand(lane, offset);
            let left_is_lower = b.u_eq(pair_side, zero);
            let cur_bits = b.load_var_u32(val_var);
            let cur_id = b.load_var_u32(id_var);
            let (partner_bits, partner_id) = if distance < 64 {
                (
                    b.subgroup_shuffle_xor(b.u32_t, cur_bits, distance),
                    b.subgroup_shuffle_xor(b.u32_t, cur_id, distance),
                )
            } else {
                b.store_wg_u32(values, lane, cur_bits);
                b.store_wg_u32(ids, lane, cur_id);
                b.workgroup_barrier();
                let partner = b.uxor(lane, offset);
                let pb = b.load_wg_u32(values, partner);
                let pi = b.load_wg_u32(ids, partner);
                b.workgroup_barrier();
                (pb, pi)
            };
            let cur_key = emit_vocab_sort_key(b, cur_bits, cur_id);
            let partner_key = emit_vocab_sort_key(b, partner_bits, partner_id);
            let equal = b.u_eq(cur_key, partner_key);
            let partner_id_first = b.u_lt(partner_id, cur_id);
            let partner_tie = b.logical_and(equal, partner_id_first);
            let partner_larger = b.u_lt(cur_key, partner_key);
            let partner_better = b.logical_or(partner_larger, partner_tie);
            let cur_id_first = b.u_lt(cur_id, partner_id);
            let cur_tie = b.logical_and(equal, cur_id_first);
            let cur_larger = b.u_lt(partner_key, cur_key);
            let cur_better = b.logical_or(cur_larger, cur_tie);
            let take_best = b.logical_eq(left_is_lower, best_first);
            let want_partner = b.select(b.bool_t, take_best, partner_better, cur_better);
            let next_bits = b.select(b.u32_t, want_partner, partner_bits, cur_bits);
            let next_id = b.select(b.u32_t, want_partner, partner_id, cur_id);
            b.store_var(val_var, next_bits);
            b.store_var(id_var, next_id);
            distance /= 2;
        }
    }
}

/// Sort bounded tiles of raw vocabulary logits or earlier candidate lists.
///
/// Each 256-lane workgroup keeps its leading `keep` values as pairs of raw F32
/// bits and token IDs. Source tiles omit IDs and use original vocabulary order.
/// Merge tiles contain complete prior lists and may use fewer than 256 active
/// lanes. Push constants are `[input_count, input_tile_stride, keep, merge]`.
#[must_use]
pub fn vocab_top_k_tiles() -> Vec<u32> {
    vocab_top_k_tiles_with_subgroup(false)
}

/// Variant of [`vocab_top_k_tiles`] using wave64 `OpGroupNonUniformShuffleXor` for all
/// intra-subgroup bitonic compare-exchange steps (`distance < 64`), reducing workgroup barriers
/// from `37` down to `6`.
#[must_use]
pub fn vocab_top_k_tiles_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 4);
    let push_var = push_var.unwrap_or(0);
    let input = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let output = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);
    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lane = b.load_input_component(lid_vec, 0);
    let tile = b.load_input_component(wid_vec, 0);
    let count = b.load_push(push_var, 0);
    let stride = b.load_push(push_var, 1);
    let keep = b.load_push(push_var, 2);
    let merge = b.load_push(push_var, 3);

    let zero = b.const_u32(0);
    let one = b.const_u32(1);
    let two = b.const_u32(2);
    let sentinel = b.const_u32(u32::MAX);
    let values = b.workgroup_u32_array(VOCAB_ARGMAX_WG_X);
    let ids = b.workgroup_u32_array(VOCAB_ARGMAX_WG_X);
    let val_var = use_subgroup_shuffle.then(|| b.local_u32_var());
    let id_var = use_subgroup_shuffle.then(|| b.local_u32_var());
    if let (Some(vv), Some(iv)) = (val_var, id_var) {
        b.store_var(vv, zero);
        b.store_var(iv, sentinel);
    } else {
        b.store_wg_u32(values, lane, zero);
        b.store_wg_u32(ids, lane, sentinel);
    }
    let base = b.umul(tile, stride);
    let entry = b.uadd(base, lane);
    let lane_used = b.u_lt(lane, stride);
    let entry_present = b.u_lt(entry, count);
    let valid = b.logical_and(lane_used, entry_present);
    b.emit_if(valid, |b| {
        let first_pass = b.u_eq(merge, zero);
        b.emit_if_else(
            first_pass,
            |b| {
                let value = b.load_sb_u32(input, entry);
                if let (Some(vv), Some(iv)) = (val_var, id_var) {
                    b.store_var(vv, value);
                    b.store_var(iv, entry);
                } else {
                    b.store_wg_u32(values, lane, value);
                    b.store_wg_u32(ids, lane, entry);
                }
            },
            |b| {
                let value_index = b.umul(entry, two);
                let id_index = b.uadd(value_index, one);
                let value = b.load_sb_u32(input, value_index);
                let id = b.load_sb_u32(input, id_index);
                if let (Some(vv), Some(iv)) = (val_var, id_var) {
                    b.store_var(vv, value);
                    b.store_var(iv, id);
                } else {
                    b.store_wg_u32(values, lane, value);
                    b.store_wg_u32(ids, lane, id);
                }
            },
        );
    });
    if let (Some(vv), Some(iv)) = (val_var, id_var) {
        emit_vocab_sort_network_subgroup(&mut b, lane, vv, iv, values, ids);
    } else {
        b.workgroup_barrier();
        emit_vocab_sort_network(&mut b, lane, values, ids);
    }

    let selected = b.u_lt(lane, keep);
    b.emit_if(selected, |b| {
        let base = b.umul(tile, keep);
        let slot = b.uadd(base, lane);
        let value_index = b.umul(slot, two);
        let id_index = b.uadd(value_index, one);
        let (value, id) = if let (Some(vv), Some(iv)) = (val_var, id_var) {
            (b.load_var_u32(vv), b.load_var_u32(iv))
        } else {
            (b.load_wg_u32(values, lane), b.load_wg_u32(ids, lane))
        };
        b.store_sb_u32(output, value_index, value);
        b.store_sb_u32(output, id_index, id);
    });
    b.finish_with_local_size([VOCAB_ARGMAX_WG_X, 1, 1])
}

/// Emits packed-FP16 to F32 KV unpack SPIR-V 1.6 words for `#40` attention consumption.
///
/// Bindings: `0` read-only `cache_u32` (`u32`), `1` writable `out_f32` (`f32`).
/// Push constants (`1 × u32`): `[word_count]`. Dispatch: `(word_count.div_ceil(64), 1, 1)`.
#[must_use]
pub fn kv_unpack_f16_to_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let cache_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let w_idx = b.load_input_component(gid, 0);
    let word_count = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(w_idx, word_count);
    b.emit_if(in_bounds, |b| {
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let packed = b.load_sb_u32(cache_buf, w_idx);
        let (lo, hi) = b.unpack_half_pair(packed);
        let dst0 = b.umul(w_idx, c2);
        let dst1 = b.uadd(dst0, c1);
        b.store_sb_f32(out_buf, dst0, lo);
        b.store_sb_f32(out_buf, dst1, hi);
    });

    b.finish()
}

fn emit_q8_0_scale_and_inv(
    b: &mut ShaderBuilder,
    maximum: u32,
    native_scale: bool,
) -> (u32, u32, u32) {
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let f_127 = b.const_f32(127.0);
    let d = if native_scale {
        let c_inv127 = b.const_f32(f32::from_bits(0x3c01_0204));
        b.fmul_nc(maximum, c_inv127)
    } else {
        b.fdiv(maximum, f_127)
    };
    let scale = b.round_f16(d);
    let scale_u32 = b.bitcast(b.u32_t, scale);

    let zero_blk = b.f_eq(d, f_zero);
    let safe_denom = b.select(
        b.f32_t,
        zero_blk,
        f_one,
        if native_scale { maximum } else { d },
    );
    let numer = if native_scale { f_127 } else { f_one };
    let inv_cand = b.fdiv(numer, safe_denom);
    let inv_scale = b.select(b.f32_t, zero_blk, f_zero, inv_cand);
    (scale_u32, inv_scale, zero_blk)
}

fn emit_quantize_q8_0_lane(
    b: &mut ShaderBuilder,
    v: u32,
    inv_scale: u32,
    zero_blk: u32,
    pinned: bool,
) -> u32 {
    if pinned {
        quantize_one_q8k_lane(b, v, inv_scale, zero_blk, false)
    } else {
        let f_zero = b.const_f32(0.0);
        let f_half = b.const_f32(0.5);
        let f_one = b.const_f32(1.0);
        let i_zero = b.const_i32(0);
        let i_min = b.const_i32(-127);
        let i_max = b.const_i32(127);
        let prod = b.fmul_nc(v, inv_scale);
        let ax = b.f_abs(prod);
        let fl = b.f_floor(ax);
        let frac = b.fsub_nc(ax, fl);
        let up = b.f_ge(frac, f_half);
        let add_bit = b.select(b.f32_t, up, f_one, f_zero);
        let mag_f = b.fadd_nc(fl, add_bit);
        let mag_i = b.f32_to_i32(mag_f);
        let neg_i = b.isub(i_zero, mag_i);
        let is_neg = b.f_lt(prod, f_zero);
        let signed_q = b.select(b.i32_t, is_neg, neg_i, mag_i);
        let q_lo = b.s_max(signed_q, i_min);
        let q_clamped = b.s_min(q_lo, i_max);
        b.select(b.i32_t, zero_blk, i_zero, q_clamped)
    }
}

fn emit_quantize_q8_0_block(
    b: &mut ShaderBuilder,
    in_buf: u32,
    out_buf: u32,
    blk: u32,
    pinned: bool,
    native_scale: bool,
) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c12 = b.const_u32(12);
    let c32 = b.const_u32(32);
    let f_zero = b.const_f32(0.0);

    let in_base = b.umul(blk, c32);
    let out_base = b.umul(blk, c12);

    let max_var = b.local_f32_var();
    b.store_var(max_var, f_zero);
    b.emit_for_range(c0, c32, c1, |b, i| {
        let in_idx = b.uadd(in_base, i);
        let v = b.load_sb_f32(in_buf, in_idx);
        let av = b.f_abs(v);
        let prev = b.load_var_f32(max_var);
        let mx = b.f_max(prev, av);
        b.store_var(max_var, mx);
    });
    let maximum = b.load_var_f32(max_var);
    let (scale_u32, inv_scale, zero_blk) = emit_q8_0_scale_and_inv(b, maximum, native_scale);
    b.store_sb_u32(out_buf, out_base, scale_u32);
    let p1 = b.uadd(out_base, c1);
    let p2 = b.uadd(out_base, c2);
    let p3 = b.uadd(out_base, c3);
    b.store_sb_u32(out_buf, p1, c0);
    b.store_sb_u32(out_buf, p2, c0);
    b.store_sb_u32(out_buf, p3, c0);

    for w_j in 0_u32..8 {
        let mut qs = [0_u32; 4];
        for lane in 0_u32..4 {
            let elem_off = b.const_u32(w_j * 4 + lane);
            let elem_idx = b.uadd(in_base, elem_off);
            let v = b.load_sb_f32(in_buf, elem_idx);
            qs[usize::try_from(lane).unwrap_or(0)] =
                emit_quantize_q8_0_lane(b, v, inv_scale, zero_blk, pinned);
        }
        let packed = pack_four_i8_to_u32(b, qs);
        let dst_off = b.const_u32(4 + w_j);
        let dst_idx = b.uadd(out_base, dst_off);
        b.store_sb_u32(out_buf, dst_idx, packed);
    }
}

/// Emits pure SPIR-V 1.6 `F32 -> Q8_0` (`9` `u32` words per 32 elements) quantizer.
///
/// Matches Prism's `q8_with_input` contracts:
/// - `pinned = false, native_scale = false`: `Source` (`d = max / 127`, `round` ties away from zero)
/// - `pinned = true, native_scale = false`: `Pinned` `Q8` (`d = max / 127`, `round_ties_even`)
/// - `pinned = true, native_scale = true`: `PinnedPtq1Q8` (`d = max * 0x3c010204`, `inv = 127 / max`, `round_ties_even`)
///
/// Bindings: `0` read-only `in_f32` (`f32`), `1` writable `out_q8` (`u32`, `num_blocks * 9`).
/// Push constants (`1 × u32`): `[num_blocks]`. Dispatch: `(num_blocks.div_ceil(64), 1, 1)`.
#[must_use]
pub fn quantize_f32_to_q8_0(pinned: bool, native_scale: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let blk = b.load_input_component(gid, 0);
    let num_blocks = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(blk, num_blocks);
    b.emit_if(in_bounds, |b| {
        emit_quantize_q8_0_block(b, in_buf, out_buf, blk, pinned, native_scale);
    });

    b.finish()
}

/// Emits batched multi-token `F32 -> Q8_0` quantizer SPIR-V 1.6 words (`[tokens, blocks_per_tok * 9]`).
///
/// Bindings: `0` read-only `in_f32` (`f32`), `1` writable `out_q8` (`u32`).
/// Push constants (`2 × u32`): `[blocks_per_tok, tokens]`.
/// Dispatch: `(blocks_per_tok.div_ceil(64), tokens, 1)`.
#[must_use]
pub fn quantize_f32_to_q8_0_batched(pinned: bool, native_scale: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::U32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let blk_in_tok = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let blocks_per_tok = b.load_push(push_var, 0);
    let tokens = b.load_push(push_var, 1);

    let blk_ok = b.u_lt(blk_in_tok, blocks_per_tok);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(blk_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let tok_base = b.umul(tok, blocks_per_tok);
        let blk = b.uadd(tok_base, blk_in_tok);
        emit_quantize_q8_0_block(b, in_buf, out_buf, blk, pinned, native_scale);
    });

    b.finish()
}

/// Emits dense `F32` matrix-vector multiplication SPIR-V 1.6 words (`[cols, rows] * [cols] -> [rows]`).
///
/// Uses one 64-thread workgroup per output row for coalesced memory loads.
/// Bindings: `0` read-only `weights` (`f32`), `1` read-only `input` (`f32`), `2` writable `output` (`f32`).
/// Push constants (`2 × u32`): `[cols, rows]`. Dispatch: `(rows, 1, 1)`.
#[must_use]
pub fn f32_matvec() -> Vec<u32> {
    f32_matvec_with_subgroup(false)
}

/// Emits dense `F32` matrix-vector multiplication with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn f32_matvec_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let w_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let in_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let cols = b.load_push(push_var, 0);
    let rows = b.load_push(push_var, 1);

    let row_ok = b.u_lt(row, rows);
    b.emit_if(row_ok, |b| {
        let c0 = b.const_u32(0);
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);
        let row_base = b.umul(row, cols);

        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);
        b.emit_for_range(lid, cols, c64, |b, c| {
            let w_idx = b.uadd(row_base, c);
            let wv = b.load_sb_f32(w_buf, w_idx);
            let xv = b.load_sb_f32(in_buf, c);
            let prod = b.fmul_nc(wv, xv);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc_var, next);
        });

        let partial = b.load_var_f32(acc_var);
        let sum = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

        let is_t0 = b.u_eq(lid, c0);
        b.emit_if(is_t0, |b| {
            b.store_sb_f32(out_buf, row, sum);
        });
    });

    b.finish()
}

/// Emits batched 4-token `F32` GEMM SPIR-V 1.6 words (`[cols, rows] * [tokens, cols] -> [tokens, rows]`).
///
/// Uses one 64-thread workgroup per `(row, token_tile_4)` so each weight element is read once
/// and reused across up to 4 tokens with identical reduction order to [`f32_matvec`].
/// Bindings: `0` read-only `weights` (`f32`), `1` read-only `input` (`f32`), `2` writable `output` (`f32`).
/// Push constants (`3 × u32`): `[cols, rows, tokens]`. Dispatch: `(rows, tokens.div_ceil(4), 1)`.
#[must_use]
pub fn f32_gemm_batched() -> Vec<u32> {
    f32_gemm_batched_with_subgroup(false)
}

/// Emits batched 4-token `F32` GEMM SPIR-V 1.6 words with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn f32_gemm_batched_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 3);
    let push_var = push_var.unwrap_or(0);
    let w_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let in_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let tok_tile = b.load_input_component(wid_vec, 1);

    let cols = b.load_push(push_var, 0);
    let rows = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let c0 = b.const_u32(0);
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);
        let row_base = b.umul(row, cols);
        let (tok_clamped, tok_in_bases) = clamp_four_token_act_bases(b, tok_base, tokens, cols);

        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }

        b.emit_for_range(lid, cols, c64, |b, c| {
            let w_idx = b.uadd(row_base, c);
            let wv = b.load_sb_f32(w_buf, w_idx);
            for (&in_base, &acc_var) in tok_in_bases.iter().zip(&acc_vars) {
                let x_idx = b.uadd(in_base, c);
                let xv = b.load_sb_f32(in_buf, x_idx);
                let prod = b.fmul_nc(wv, xv);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, prod);
                b.store_var(acc_var, next);
            }
        });

        for (k, (&tk, &acc_var)) in tok_clamped.iter().zip(&acc_vars).enumerate() {
            if k > 0 && !b.uses_subgroup_shuffle() {
                b.workgroup_barrier();
            }
            let partial = b.load_var_f32(acc_var);
            let sum = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

            let is_t0 = b.u_eq(lid, c0);
            let valid = b.u_lt(tk, tokens);
            let write_ok = b.logical_and(is_t0, valid);
            b.emit_if(write_ok, |b| {
                let tok_out = b.umul(tk, rows);
                let out_idx = b.uadd(tok_out, row);
                b.store_sb_f32(out_buf, out_idx, sum);
            });
        }
    });

    b.finish()
}

/// Emits dense `F32` `vec4` matrix-vector multiplication SPIR-V 1.6 words (`cols % 4 == 0`).
///
/// Uses 128-bit `vec4` global loads for 4x fewer load instructions when weights and activations are
/// 16-byte aligned and `cols % 4 == 0`.
/// Bindings: `0` read-only `weights` (`vec4`), `1` read-only `input` (`vec4`), `2` writable `output` (`f32`).
/// Push constants (`2 × u32`): `[cols, rows]`. Dispatch: `(rows, 1, 1)`.
#[must_use]
pub fn f32_matvec_vec4() -> Vec<u32> {
    f32_matvec_vec4_with_subgroup(false)
}

/// Emits dense `F32` `vec4` matrix-vector multiplication with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn f32_matvec_vec4_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let w_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadOnly);
    let in_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let cols = b.load_push(push_var, 0);
    let rows = b.load_push(push_var, 1);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let row_ok = b.u_lt(row, rows);
    let cols_mod4 = b.uand(cols, c3);
    let cols_ok = b.u_eq(cols_mod4, c0);
    let in_bounds = b.logical_and(row_ok, cols_ok);

    b.emit_if(in_bounds, |b| {
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);
        let vec_cols = b.ushr(cols, c2);
        let row_vec_base = b.umul(row, vec_cols);

        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);
        b.emit_for_range(lid, vec_cols, c64, |b, vc| {
            let w_idx = b.uadd(row_vec_base, vc);
            let wv = b.load_sb_vec4(w_buf, w_idx);
            let xv = b.load_sb_vec4(in_buf, vc);
            let prod = b.fmul_vec4_nc(wv, xv);
            let sum4 = sum_vec4_components(b, prod);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, sum4);
            b.store_var(acc_var, next);
        });

        let partial = b.load_var_f32(acc_var);
        let sum = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

        let is_t0 = b.u_eq(lid, c0);
        b.emit_if(is_t0, |b| {
            b.store_sb_f32(out_buf, row, sum);
        });
    });

    b.finish()
}

fn emit_f32_gemm_vec4_accum_four_tokens(
    b: &mut ShaderBuilder,
    in_buf: u32,
    wv: u32,
    vc: u32,
    tok_in_bases: &[u32; 4],
    acc_vars: &[u32; 4],
) {
    for (&in_base, &acc_var) in tok_in_bases.iter().zip(acc_vars) {
        let x_idx = b.uadd(in_base, vc);
        let xv = b.load_sb_vec4(in_buf, x_idx);
        let prod = b.fmul_vec4_nc(wv, xv);
        let sum4 = sum_vec4_components(b, prod);
        let prev = b.load_var_f32(acc_var);
        let next = b.fadd_nc(prev, sum4);
        b.store_var(acc_var, next);
    }
}

fn emit_wave64_reduce_lds(
    b: &mut ShaderBuilder,
    wg_reduce: u32,
    wave_y: u32,
    lid: u32,
    val: u32,
) -> u32 {
    let c64 = b.const_u32(WORKGROUP_X);
    let wave_base = b.umul(wave_y, c64);
    let tid = b.uadd(wave_base, lid);
    b.store_wg_f32(wg_reduce, tid, val);
    b.workgroup_barrier();
    for stride in [32_u32, 16, 8, 4, 2, 1] {
        let sc = b.const_u32(stride);
        let active = b.u_lt(lid, sc);
        b.emit_if(active, |b| {
            let other_idx = b.uadd(tid, sc);
            let other = b.load_wg_f32(wg_reduce, other_idx);
            let cur = b.load_wg_f32(wg_reduce, tid);
            let reduced = b.fadd_nc(cur, other);
            b.store_wg_f32(wg_reduce, tid, reduced);
        });
        b.workgroup_barrier();
    }
    b.load_wg_f32(wg_reduce, wave_base)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares wave64 reduction and conditional token output epilogue across 4-token and 32-token F32 vec4 GEMM kernels."
)]
fn emit_f32_gemm_vec4_reduce_and_store(
    b: &mut ShaderBuilder,
    out_buf: u32,
    wg_reduce: Option<u32>,
    wave_y: Option<u32>,
    lid: u32,
    row: u32,
    rows: u32,
    tokens: u32,
    tok_clamped: &[u32; 4],
    acc_vars: &[u32; 4],
) {
    let c0 = b.const_u32(0);
    for (k, (&tk, &acc_var)) in tok_clamped.iter().zip(acc_vars).enumerate() {
        if k > 0 && !b.uses_subgroup_shuffle() {
            b.workgroup_barrier();
        }
        let partial = b.load_var_f32(acc_var);
        let sum = match (b.uses_subgroup_shuffle(), wave_y) {
            (false, Some(wy)) => {
                emit_wave64_reduce_lds(b, wg_reduce.unwrap_or(0), wy, lid, partial)
            }
            _ => emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false),
        };

        let is_t0 = b.u_eq(lid, c0);
        let valid = b.u_lt(tk, tokens);
        let write_ok = b.logical_and(is_t0, valid);
        b.emit_if(write_ok, |b| {
            let tok_out = b.umul(tk, rows);
            let out_idx = b.uadd(tok_out, row);
            b.store_sb_f32(out_buf, out_idx, sum);
        });
    }
}

/// Emits batched 4-token `F32` `vec4` GEMM SPIR-V 1.6 words (`cols % 4 == 0`).
///
/// Bindings: `0` read-only `weights` (`vec4`), `1` read-only `input` (`vec4`), `2` writable `output` (`f32`).
/// Push constants (`3 × u32`): `[cols, rows, tokens]`. Dispatch: `(rows, tokens.div_ceil(4), 1)`.
#[must_use]
pub fn f32_gemm_batched_vec4() -> Vec<u32> {
    f32_gemm_batched_vec4_with_subgroup(false)
}

/// Emits batched 4-token `F32` `vec4` GEMM SPIR-V 1.6 words with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn f32_gemm_batched_vec4_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 3);
    let push_var = push_var.unwrap_or(0);
    let w_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadOnly);
    let in_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let tok_tile = b.load_input_component(wid_vec, 1);

    let cols = b.load_push(push_var, 0);
    let rows = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let cols_mod4 = b.uand(cols, c3);
    let cols_ok = b.u_eq(cols_mod4, c0);
    let bounds0 = b.logical_and(row_ok, tok_ok);
    let in_bounds = b.logical_and(bounds0, cols_ok);

    b.emit_if(in_bounds, |b| {
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);
        let vec_cols = b.ushr(cols, c2);
        let row_vec_base = b.umul(row, vec_cols);
        let (tok_clamped, tok_in_bases) = clamp_four_token_act_bases(b, tok_base, tokens, vec_cols);

        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }

        b.emit_for_range(lid, vec_cols, c64, |b, vc| {
            let w_idx = b.uadd(row_vec_base, vc);
            let wv = b.load_sb_vec4(w_buf, w_idx);
            emit_f32_gemm_vec4_accum_four_tokens(b, in_buf, wv, vc, &tok_in_bases, &acc_vars);
        });

        emit_f32_gemm_vec4_reduce_and_store(
            b,
            out_buf,
            wg_reduce,
            None,
            lid,
            row,
            rows,
            tokens,
            &tok_clamped,
            &acc_vars,
        );
    });

    b.finish()
}

struct F32Gemm32TokLoopCtx {
    w_buf: u32,
    in_buf: u32,
    smem_w: u32,
    lid: u32,
    is_wave0: u32,
    vec_cols: u32,
    row_vec_base: u32,
}

fn emit_f32_gemm_32tok_vec4_k_loop(
    b: &mut ShaderBuilder,
    ctx: &F32Gemm32TokLoopCtx,
    tok_in_bases: &[u32; 4],
    acc_vars: &[u32; 4],
) {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c6 = b.const_u32(6);
    let c64 = b.const_u32(WORKGROUP_X);
    let w_pre = b.local_vec4_var();
    let has_vec = b.u_lt(c0, ctx.vec_cols);

    b.emit_if(has_vec, |b| {
        let vec_cols_m1 = b.usub(ctx.vec_cols, c1);
        let full_tiles = b.ushr(vec_cols_m1, c6);
        let num_tiles = b.uadd(full_tiles, c1);

        let lid_in_range = b.u_lt(ctx.lid, ctx.vec_cols);
        let load0_ok = b.logical_and(ctx.is_wave0, lid_in_range);
        b.emit_if(load0_ok, |b| {
            let w_idx = b.uadd(ctx.row_vec_base, ctx.lid);
            let wv0 = b.load_sb_vec4(ctx.w_buf, w_idx);
            b.store_wg_vec4(ctx.smem_w, ctx.lid, wv0);
        });
        b.workgroup_barrier();

        b.emit_for_range(c0, num_tiles, c1, |b, tile| {
            let cur_buf = b.uand(tile, c1);
            let next_buf = b.uxor(cur_buf, c1);
            let next_tile = b.uadd(tile, c1);
            let has_next = b.u_lt(next_tile, num_tiles);
            let next_k_base = b.ushl(next_tile, c6);
            let next_vc = b.uadd(next_k_base, ctx.lid);
            let next_vc_ok = b.u_lt(next_vc, ctx.vec_cols);
            let prefetch_ok = b.logical_and(ctx.is_wave0, next_vc_ok);

            b.emit_if(prefetch_ok, |b| {
                let w_next_idx = b.uadd(ctx.row_vec_base, next_vc);
                let w_next_v = b.load_sb_vec4(ctx.w_buf, w_next_idx);
                b.store_var(w_pre, w_next_v);
            });

            let cur_k_base = b.ushl(tile, c6);
            let cur_vc = b.uadd(cur_k_base, ctx.lid);
            let cur_vc_ok = b.u_lt(cur_vc, ctx.vec_cols);
            let cur_smem_base = b.umul(cur_buf, c64);
            b.emit_if(cur_vc_ok, |b| {
                let smem_idx = b.uadd(cur_smem_base, ctx.lid);
                let wv = b.load_wg_vec4(ctx.smem_w, smem_idx);
                emit_f32_gemm_vec4_accum_four_tokens(
                    b,
                    ctx.in_buf,
                    wv,
                    cur_vc,
                    tok_in_bases,
                    acc_vars,
                );
            });

            b.emit_if(has_next, |b| {
                let next_smem_base = b.umul(next_buf, c64);
                b.emit_if(prefetch_ok, |b| {
                    let w_next_v = b.load_var_vec4(w_pre);
                    let next_smem_idx = b.uadd(next_smem_base, ctx.lid);
                    b.store_wg_vec4(ctx.smem_w, next_smem_idx, w_next_v);
                });
                b.workgroup_barrier();
            });
        });
    });
}

/// Emits 32-token double-buffered shared-weight `F32` `vec4` GEMM SPIR-V 1.6 words (`cols % 4 == 0`).
///
/// Uses `local_size = [64, 8, 1]` and `smem_w[2 * 64]` (`vec4f32`, `2 KiB` workgroup shared memory)
/// to stage 256-col K-tiles once per workgroup while each of the 8 wave64s accumulates 4 tokens
/// in exact `vc = lid, lid+64, ...` order.
///
/// Bindings: `0` read-only `weights` (`vec4`), `1` read-only `input` (`vec4`), `2` writable `output` (`f32`).
/// Push constants (`3 × u32`): `[cols, rows, tokens]`. Dispatch: `(rows, tokens.div_ceil(32), 1)`.
#[must_use]
pub fn f32_gemm_32tok_vec4() -> Vec<u32> {
    f32_gemm_32tok_vec4_with_subgroup(false)
}

/// Emits 32-token double-buffered shared-weight `F32` `vec4` GEMM SPIR-V 1.6 words with optional wave64 subgroup shuffle reduction.
#[must_use]
pub fn f32_gemm_32tok_vec4_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 3);
    let push_var = push_var.unwrap_or(0);
    let w_buf = b.storage_buffer(0, ElemType::Vec4, AccessMode::ReadOnly);
    let in_buf = b.storage_buffer(1, ElemType::Vec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let smem_w = b.workgroup_vec4_array(2 * WORKGROUP_X);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(8 * WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let wy = b.load_input_component(lid_vec, 1);
    let row = b.load_input_component(wid_vec, 0);
    let tok_tile = b.load_input_component(wid_vec, 1);

    let cols = b.load_push(push_var, 0);
    let rows = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c32 = b.const_u32(32);

    let tok_tile_base = b.umul(tok_tile, c32);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_tile_base, tokens);
    let cols_mod4 = b.uand(cols, c3);
    let cols_ok = b.u_eq(cols_mod4, c0);
    let bounds0 = b.logical_and(row_ok, tok_ok);
    let in_bounds = b.logical_and(bounds0, cols_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let vec_cols = b.ushr(cols, c2);
        let row_vec_base = b.umul(row, vec_cols);
        let wy4 = b.umul(wy, c4);
        let tok_base = b.uadd(tok_tile_base, wy4);
        let (tok_clamped, tok_in_bases) = clamp_four_token_act_bases(b, tok_base, tokens, vec_cols);

        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }
        let loop_ctx = F32Gemm32TokLoopCtx {
            w_buf,
            in_buf,
            smem_w,
            lid,
            is_wave0: b.u_eq(wy, c0),
            vec_cols,
            row_vec_base,
        };
        emit_f32_gemm_32tok_vec4_k_loop(b, &loop_ctx, &tok_in_bases, &acc_vars);
        emit_f32_gemm_vec4_reduce_and_store(
            b,
            out_buf,
            wg_reduce,
            Some(wy),
            lid,
            row,
            rows,
            tokens,
            &tok_clamped,
            &acc_vars,
        );
    });

    b.finish_with_local_size([WORKGROUP_X, 8, 1])
}

/// Emits dense `F32` `LoRA` B accumulation SPIR-V 1.6 words (`output[row] += scale * dot(B[:, row], ranks)`).
///
/// Bindings: `0` read-only `b_weights` (`f32`, `[rank, out_features]` row-major coalesced),
/// `1` read-only `ranks` (`f32`, `[rank]`), `2` read-write `output` (`f32`, `[out_features]`).
/// Push constants (`3 × u32`): `[out_features, rank, scale_bits]`.
/// Dispatch: `(out_features.div_ceil(64), 1, 1)`.
#[must_use]
pub fn lora_b_accum_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let b_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let ranks_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let out_features = b.load_push(push_var, 0);
    let rank = b.load_push(push_var, 1);
    let scale_bits = b.load_push(push_var, 2);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let in_bounds = b.u_lt(row, out_features);
    b.emit_if(in_bounds, |b| {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let f_zero = b.const_f32(0.0);

        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);
        b.emit_for_range(c0, rank, c1, |b, r| {
            let rank_base = b.umul(r, out_features);
            let b_idx = b.uadd(rank_base, row);
            let bv = b.load_sb_f32(b_buf, b_idx);
            let rv = b.load_sb_f32(ranks_buf, r);
            let prod = b.fmul_nc(bv, rv);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, prod);
            b.store_var(acc_var, next);
        });

        let dot = b.load_var_f32(acc_var);
        let scaled = b.fmul_nc(dot, scale);
        let cur = b.load_sb_f32(out_buf, row);
        let updated = b.fadd_nc(cur, scaled);
        b.store_sb_f32(out_buf, row, updated);
    });

    b.finish()
}

/// Emits batched 4-token `F32` `LoRA` B accumulation SPIR-V 1.6 words (`output[t, row] += scale * dot(B[:, row], ranks[t])`).
///
/// Bindings: `0` read-only `b_weights` (`f32`, `[rank, out_features]` row-major coalesced),
/// `1` read-only `ranks` (`f32`, `[tokens, rank]`), `2` read-write `output` (`f32`, `[tokens, out_features]`).
/// Push constants (`4 × u32`): `[out_features, rank, tokens, scale_bits]`.
/// Dispatch: `(out_features.div_ceil(64), tokens.div_ceil(4), 1)`.
#[must_use]
pub fn lora_b_accum_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 4);
    let push_var = push_var.unwrap_or(0);
    let b_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let ranks_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let row = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);
    let out_features = b.load_push(push_var, 0);
    let rank = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, out_features);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let f_zero = b.const_f32(0.0);
        let (tok_clamped, tok_rank_bases) = clamp_four_token_act_bases(b, tok_base, tokens, rank);

        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }

        b.emit_for_range(c0, rank, c1, |b, r| {
            let rank_base = b.umul(r, out_features);
            let b_idx = b.uadd(rank_base, row);
            let bv = b.load_sb_f32(b_buf, b_idx);
            for (&r_base, &acc_var) in tok_rank_bases.iter().zip(&acc_vars) {
                let r_idx = b.uadd(r_base, r);
                let rv = b.load_sb_f32(ranks_buf, r_idx);
                let prod = b.fmul_nc(bv, rv);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, prod);
                b.store_var(acc_var, next);
            }
        });

        for (&tk, &acc_var) in tok_clamped.iter().zip(&acc_vars) {
            let valid = b.u_lt(tk, tokens);
            b.emit_if(valid, |b| {
                let dot = b.load_var_f32(acc_var);
                let scaled = b.fmul_nc(dot, scale);
                let tok_out = b.umul(tk, out_features);
                let out_idx = b.uadd(tok_out, row);
                let cur = b.load_sb_f32(out_buf, out_idx);
                let updated = b.fadd_nc(cur, scaled);
                b.store_sb_f32(out_buf, out_idx, updated);
            });
        }
    });

    b.finish()
}

/// Emits GPU in-place unit-direction residual output projection SPIR-V 1.6 words.
///
/// Computes `y[row, :] -= alpha * excess * d`, where `excess = max(0.0, (y . d) - threshold)`
/// when `threshold_enabled != 0` (leaving `y` bit-exact untouched when `y . d <= threshold`),
/// or `excess = y . d` when `threshold_enabled == 0`, with optional exact L2 norm preservation.
/// Bindings: `0` read-write `y` (`f32`, `[rows, dim]`), `1` read-only `d` (`f32`, `[dim]`).
/// Push constants (`6 × u32`):
/// `[dim, alpha_bits, norm_preserving_flag, d_norm_sq_bits, threshold_bits, threshold_enabled]`.
/// Dispatch: `(1, rows, 1)`.
#[must_use]
pub fn residual_project_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 6);
    let push_var = push_var.unwrap_or(0);
    let y_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let d_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let wg_dot = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));
    let wg_nsq = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 1);

    let dim = b.load_push(push_var, 0);
    let alpha_bits = b.load_push(push_var, 1);
    let np_flag = b.load_push(push_var, 2);
    let d_norm_sq_bits = b.load_push(push_var, 3);
    let threshold_bits = b.load_push(push_var, 4);
    let threshold_enabled = b.load_push(push_var, 5);
    let alpha = b.bitcast(b.f32_t, alpha_bits);
    let d_norm_sq = b.bitcast(b.f32_t, d_norm_sq_bits);
    let threshold = b.bitcast(b.f32_t, threshold_bits);

    let c0 = b.const_u32(0);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let f_two = b.const_f32(2.0);
    let f_floor = b.const_f32(1e-24);

    let dim_ok = b.u_ne(dim, c0);
    b.emit_if(dim_ok, |b| {
        let base = b.umul(row, dim);
        let dot_var = b.local_f32_var();
        let nsq_var = b.local_f32_var();
        b.store_var(dot_var, f_zero);
        b.store_var(nsq_var, f_zero);

        b.emit_for_range(lid, dim, c64, |b, i| {
            let idx = b.uadd(base, i);
            let yv = b.load_sb_f32(y_buf, idx);
            let dv = b.load_sb_f32(d_buf, i);
            let yd = b.fmul_nc(yv, dv);
            let yy = b.fmul_nc(yv, yv);
            let prev_d = b.load_var_f32(dot_var);
            let next_d = b.fadd_nc(prev_d, yd);
            b.store_var(dot_var, next_d);
            let prev_n = b.load_var_f32(nsq_var);
            let next_n = b.fadd_nc(prev_n, yy);
            b.store_var(nsq_var, next_n);
        });

        let dot_partial = b.load_var_f32(dot_var);
        let nsq_partial = b.load_var_f32(nsq_var);
        let dot_yd = emit_wg_reduce_64_val(b, wg_dot, lid, dot_partial, false);
        let norm_sq_before = emit_wg_reduce_64_val(b, wg_nsq, lid, nsq_partial, false);

        let want_thresh = b.u_ne(threshold_enabled, c0);
        let want_unthresh = b.u_eq(threshold_enabled, c0);
        let diff_tau = b.fsub_nc(dot_yd, threshold);
        let clamped_excess = b.f_max(f_zero, diff_tau);
        let excess = b.select(b.f32_t, want_thresh, clamped_excess, dot_yd);
        let above_tau = b.f_gt(dot_yd, threshold);
        let should_apply = b.logical_or(want_unthresh, above_tau);

        b.emit_if(should_apply, |b| {
            let coeff = b.fmul_nc(alpha, excess);
            let rescale_var = b.local_f32_var();
            b.store_var(rescale_var, f_one);

            let want_np = b.u_ne(np_flag, c0);
            b.emit_if(want_np, |b| {
                let two_c = b.fmul_nc(f_two, coeff);
                let sub_term = b.fmul_nc(two_c, dot_yd);
                let cc = b.fmul_nc(coeff, coeff);
                let add_term = b.fmul_nc(cc, d_norm_sq);
                let rem = b.fsub_nc(norm_sq_before, sub_term);
                let norm_sq_after = b.fadd_nc(rem, add_term);
                let after_ok = b.f_gt(norm_sq_after, f_floor);
                let before_ok = b.f_gt(norm_sq_before, f_zero);
                let both_ok = b.logical_and(after_ok, before_ok);
                b.emit_if(both_ok, |b| {
                    let ratio = b.fdiv(norm_sq_before, norm_sq_after);
                    let rs = b.f_sqrt(ratio);
                    b.store_var(rescale_var, rs);
                });
            });

            let rescale = b.load_var_f32(rescale_var);
            b.emit_for_range(lid, dim, c64, |b, i| {
                let idx = b.uadd(base, i);
                let yv = b.load_sb_f32(y_buf, idx);
                let dv = b.load_sb_f32(d_buf, i);
                let sub = b.fmul_nc(coeff, dv);
                let diff = b.fsub_nc(yv, sub);
                let updated = b.fmul_nc(diff, rescale);
                b.store_sb_f32(y_buf, idx, updated);
            });
        });
    });

    b.finish()
}

/// Emits GPU in-place `SB2STR02` v2 multi-direction CAST-gated half-space residual steering SPIR-V 1.6 words.
///
/// Mirrors `ResidualSteeringBundle::apply_layer_in_place`:
/// - Optional CAST gate (`flags & 4`): computes `g = y . cast_buf`; skips write if `g <= cast_threshold`.
/// - Simultaneous multi-direction steering (`rank in 1..=4`): computes `dot_j = y . basis[j, :]`
///   and `coeff_j = global_alpha * alpha_j * excess_j`, where `excess_j = max(0.0, dot_j - tau_j)`
///   when `flags & 1 != 0` (`rectified_half_space`) or `dot_j` otherwise.
/// - Skips touching `y` when all coefficients evaluate to `0.0`.
/// - Applies `y[row, i] -= sum_j coeff_j * basis[j, i]`, and when `flags & 2 != 0` (`norm_preserving`),
///   rescales `y[row, :]` by `sqrt(norm_sq_before / norm_sq_after)` if `norm_sq_after > 1e-24 && norm_sq_before > 0.0`.
///
/// Bindings: `0` read-write `y_buf` (`f32`, `[rows, dim]`), `1` read-only `basis_buf` (`f32`, `[rank, dim]`),
/// `2` read-only `cast_buf` (`f32`, `[dim]`).
/// Push constants (`13 × u32`): `[dim, rank, flags, cast_threshold_bits, global_alpha_bits, alpha_0..3_bits, threshold_0..3_bits]`.
/// Dispatch: `(1, rows, 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Single self-contained v2 multi-direction CAST-gated half-space steering SPIR-V kernel."
)]
pub fn residual_steer_v2_f32_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 13);
    let push_var = push_var.unwrap_or(0);
    let y_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadWrite);
    let basis_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let cast_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadOnly);

    let wg_cast = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));
    let wg_dots = [
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X)),
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X)),
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X)),
        (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X)),
    ];
    let wg_nsq_before = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));
    let wg_nsq_after = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 1);

    let dim = b.load_push(push_var, 0);
    let rank = b.load_push(push_var, 1);
    let flags = b.load_push(push_var, 2);
    let cast_threshold_bits = b.load_push(push_var, 3);
    let global_alpha_bits = b.load_push(push_var, 4);
    let alpha_bits = [
        b.load_push(push_var, 5),
        b.load_push(push_var, 6),
        b.load_push(push_var, 7),
        b.load_push(push_var, 8),
    ];
    let tau_bits = [
        b.load_push(push_var, 9),
        b.load_push(push_var, 10),
        b.load_push(push_var, 11),
        b.load_push(push_var, 12),
    ];
    let f32_t = b.f32_t;
    let u32_t = b.u32_t;
    let alphas = [
        b.bitcast(f32_t, alpha_bits[0]),
        b.bitcast(f32_t, alpha_bits[1]),
        b.bitcast(f32_t, alpha_bits[2]),
        b.bitcast(f32_t, alpha_bits[3]),
    ];
    let taus = [
        b.bitcast(f32_t, tau_bits[0]),
        b.bitcast(f32_t, tau_bits[1]),
        b.bitcast(f32_t, tau_bits[2]),
        b.bitcast(f32_t, tau_bits[3]),
    ];
    let cast_threshold = b.bitcast(f32_t, cast_threshold_bits);
    let global_alpha = b.bitcast(f32_t, global_alpha_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c4 = b.const_u32(4);
    let c5 = b.const_u32(5);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_floor = b.const_f32(1e-24);

    let dim_ok = b.u_ne(dim, c0);
    let rank_at_least_1 = b.u_ge(rank, c1);
    let rank_at_most_4 = b.u_lt(rank, c5);
    let rank_ok = b.logical_and(rank_at_least_1, rank_at_most_4);
    let alpha_pos = b.f_gt(global_alpha, f_zero);
    let dim_rank_ok = b.logical_and(dim_ok, rank_ok);
    let run_ok = b.logical_and(dim_rank_ok, alpha_pos);

    b.emit_if(run_ok, |b| {
        let base = b.umul(row, dim);
        let cast_pass_var = b.local_u32_var();
        let cast_acc_var = b.local_f32_var();
        b.store_var(cast_pass_var, c1);

        let cast_flag_bits = b.uand(flags, c4);
        let has_cast = b.u_ne(cast_flag_bits, c0);
        b.emit_if(has_cast, |b| {
            b.store_var(cast_acc_var, f_zero);
            b.emit_for_range(lid, dim, c64, |b, i| {
                let idx = b.uadd(base, i);
                let yv = b.load_sb_f32(y_buf, idx);
                let cv = b.load_sb_f32(cast_buf, i);
                let prod = b.fmul_nc(yv, cv);
                let prev = b.load_var_f32(cast_acc_var);
                let next = b.fadd_nc(prev, prod);
                b.store_var(cast_acc_var, next);
            });
            let cast_partial = b.load_var_f32(cast_acc_var);
            let cast_dot = emit_wg_reduce_64_val(b, wg_cast, lid, cast_partial, false);
            let cast_ok = b.f_gt(cast_dot, cast_threshold);
            let cast_flag = b.select(u32_t, cast_ok, c1, c0);
            b.store_var(cast_pass_var, cast_flag);
        });

        let cast_gate_open = b.load_var_u32(cast_pass_var);
        let cast_passed = b.u_ne(cast_gate_open, c0);
        b.emit_if(cast_passed, |b| {
            let rect_bits = b.uand(flags, c1);
            let is_rectified = b.u_ne(rect_bits, c0);
            let np_bits = b.uand(flags, c2);
            let want_np = b.u_ne(np_bits, c0);

            let dot_vars = [
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
            ];
            let coeff_vars = [
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
                b.local_f32_var(),
            ];
            let nsq_before_var = b.local_f32_var();
            let nsq_before_reduced_var = b.local_f32_var();
            let nsq_after_var = b.local_f32_var();
            let delta_var = b.local_f32_var();

            for j in 0..4 {
                b.store_var(dot_vars[j], f_zero);
                b.store_var(coeff_vars[j], f_zero);
            }
            b.store_var(nsq_before_var, f_zero);
            b.store_var(nsq_before_reduced_var, f_zero);

            b.emit_for_range(lid, dim, c64, |b, i| {
                let idx = b.uadd(base, i);
                let yv = b.load_sb_f32(y_buf, idx);
                b.emit_if(want_np, |b| {
                    let yy = b.fmul_nc(yv, yv);
                    let prev_n = b.load_var_f32(nsq_before_var);
                    let next_n = b.fadd_nc(prev_n, yy);
                    b.store_var(nsq_before_var, next_n);
                });
                for (j, &dot_var) in dot_vars.iter().enumerate() {
                    let j_const = b.const_u32(u32::try_from(j).unwrap_or(0));
                    let j_active = b.u_lt(j_const, rank);
                    b.emit_if(j_active, |b| {
                        let basis_row = b.umul(j_const, dim);
                        let b_idx = b.uadd(basis_row, i);
                        let dv = b.load_sb_f32(basis_buf, b_idx);
                        let yd = b.fmul_nc(yv, dv);
                        let prev_d = b.load_var_f32(dot_var);
                        let next_d = b.fadd_nc(prev_d, yd);
                        b.store_var(dot_var, next_d);
                    });
                }
            });

            for j in 0..4 {
                let j_const = b.const_u32(u32::try_from(j).unwrap_or(0));
                let j_active = b.u_lt(j_const, rank);
                b.emit_if(j_active, |b| {
                    let dot_partial = b.load_var_f32(dot_vars[j]);
                    let dot_j = emit_wg_reduce_64_val(b, wg_dots[j], lid, dot_partial, false);
                    let scaled_alpha_j = b.fmul_nc(global_alpha, alphas[j]);
                    let gt_tau = b.f_gt(dot_j, taus[j]);
                    let diff_tau = b.fsub_nc(dot_j, taus[j]);
                    let excess_j = b.f_max(f_zero, diff_tau);
                    let rect_coeff = b.fmul_nc(scaled_alpha_j, excess_j);
                    let rect_gated = b.select(f32_t, gt_tau, rect_coeff, f_zero);
                    let lin_coeff = b.fmul_nc(scaled_alpha_j, dot_j);
                    let coeff_j = b.select(f32_t, is_rectified, rect_gated, lin_coeff);
                    b.store_var(coeff_vars[j], coeff_j);
                });
            }

            b.emit_if(want_np, |b| {
                let nsq_partial = b.load_var_f32(nsq_before_var);
                let nsq_before = emit_wg_reduce_64_val(b, wg_nsq_before, lid, nsq_partial, false);
                b.store_var(nsq_before_reduced_var, nsq_before);
            });

            let c0_loaded = b.load_var_f32(coeff_vars[0]);
            let c1_loaded = b.load_var_f32(coeff_vars[1]);
            let c2_loaded = b.load_var_f32(coeff_vars[2]);
            let c3_loaded = b.load_var_f32(coeff_vars[3]);
            let abs0 = b.f_abs(c0_loaded);
            let abs1 = b.f_abs(c1_loaded);
            let abs2 = b.f_abs(c2_loaded);
            let abs3 = b.f_abs(c3_loaded);
            let nz0 = b.f_gt(abs0, f_zero);
            let nz1 = b.f_gt(abs1, f_zero);
            let nz2 = b.f_gt(abs2, f_zero);
            let nz3 = b.f_gt(abs3, f_zero);
            let low_pair_nonzero = b.logical_or(nz0, nz1);
            let high_pair_nonzero = b.logical_or(nz2, nz3);
            let any_nonzero = b.logical_or(low_pair_nonzero, high_pair_nonzero);

            b.emit_if(any_nonzero, |b| {
                let active_coeffs = [c0_loaded, c1_loaded, c2_loaded, c3_loaded];
                b.store_var(nsq_after_var, f_zero);

                b.emit_for_range(lid, dim, c64, |b, i| {
                    b.store_var(delta_var, f_zero);
                    for (j, &c_val) in active_coeffs.iter().enumerate() {
                        let j_const = b.const_u32(u32::try_from(j).unwrap_or(0));
                        let j_active = b.u_lt(j_const, rank);
                        b.emit_if(j_active, |b| {
                            let basis_row = b.umul(j_const, dim);
                            let b_idx = b.uadd(basis_row, i);
                            let dv = b.load_sb_f32(basis_buf, b_idx);
                            let term = b.fmul_nc(c_val, dv);
                            let prev_delta = b.load_var_f32(delta_var);
                            let next_delta = b.fadd_nc(prev_delta, term);
                            b.store_var(delta_var, next_delta);
                        });
                    }
                    let idx = b.uadd(base, i);
                    let yv = b.load_sb_f32(y_buf, idx);
                    let delta = b.load_var_f32(delta_var);
                    let updated = b.fsub_nc(yv, delta);
                    b.store_sb_f32(y_buf, idx, updated);
                    b.emit_if(want_np, |b| {
                        let uu = b.fmul_nc(updated, updated);
                        let prev_a = b.load_var_f32(nsq_after_var);
                        let next_a = b.fadd_nc(prev_a, uu);
                        b.store_var(nsq_after_var, next_a);
                    });
                });

                b.emit_if(want_np, |b| {
                    let nsq_after_partial = b.load_var_f32(nsq_after_var);
                    let nsq_after =
                        emit_wg_reduce_64_val(b, wg_nsq_after, lid, nsq_after_partial, false);
                    let nsq_before = b.load_var_f32(nsq_before_reduced_var);
                    let after_ok = b.f_gt(nsq_after, f_floor);
                    let before_ok = b.f_gt(nsq_before, f_zero);
                    let do_rescale = b.logical_and(after_ok, before_ok);
                    b.emit_if(do_rescale, |b| {
                        let ratio = b.fdiv(nsq_before, nsq_after);
                        let rescale = b.f_sqrt(ratio);
                        b.emit_for_range(lid, dim, c64, |b, i| {
                            let idx = b.uadd(base, i);
                            let yv = b.load_sb_f32(y_buf, idx);
                            let rescaled = b.fmul_nc(yv, rescale);
                            b.store_sb_f32(y_buf, idx, rescaled);
                        });
                    });
                });
            });
        });
    });

    b.finish()
}

/// Emits packed `F16` matrix-vector multiplication (`UnpackHalf2x16`) with optional wave64 subgroup shuffle reduction.
///
/// Bindings: `0` read-only packed `f16x2` weights (`u32`, `[rows, cols.div_ceil(2)]`),
/// `1` read-only `input` (`f32`), `2` writable `output` (`f32`).
/// Push constants (`2 × u32`): `[cols, rows]`. Dispatch: `(rows, 1, 1)`.
#[must_use]
pub fn f16_matvec_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let w_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let in_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let cols = b.load_push(push_var, 0);
    let rows = b.load_push(push_var, 1);

    let row_ok = b.u_lt(row, rows);
    b.emit_if(row_ok, |b| {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);
        let cols_p1 = b.uadd(cols, c1);
        let col_words = b.ushr(cols_p1, c1);
        let row_base = b.umul(row, col_words);

        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);
        b.emit_for_range(lid, col_words, c64, |b, pair_idx| {
            let w_idx = b.uadd(row_base, pair_idx);
            let w_packed = b.load_sb_u32(w_buf, w_idx);
            let (w0, w1) = b.unpack_half_pair(w_packed);
            let c0_idx = b.ushl(pair_idx, c1);
            let c1_idx = b.uadd(c0_idx, c1);

            let x0 = b.load_sb_f32(in_buf, c0_idx);
            let p0 = b.fmul_nc(w0, x0);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, p0);
            b.store_var(acc_var, next);

            let has_hi = b.u_lt(c1_idx, cols);
            b.emit_if(has_hi, |b| {
                let x1 = b.load_sb_f32(in_buf, c1_idx);
                let p1 = b.fmul_nc(w1, x1);
                let prev2 = b.load_var_f32(acc_var);
                let next2 = b.fadd_nc(prev2, p1);
                b.store_var(acc_var, next2);
            });
        });

        let partial = b.load_var_f32(acc_var);
        let sum = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

        let is_t0 = b.u_eq(lid, c0);
        b.emit_if(is_t0, |b| {
            b.store_sb_f32(out_buf, row, sum);
        });
    });

    b.finish()
}

/// Emits batched 4-token packed `F16` GEMM (`UnpackHalf2x16`) with optional wave64 subgroup shuffle reduction.
///
/// Bindings: `0` read-only packed `f16x2` weights (`u32`, `[rows, cols.div_ceil(2)]`),
/// `1` read-only `input` (`f32`, `[tokens, cols]`), `2` writable `output` (`f32`, `[tokens, rows]`).
/// Push constants (`3 × u32`): `[cols, rows, tokens]`. Dispatch: `(rows, tokens.div_ceil(4), 1)`.
#[must_use]
pub fn f16_gemm_batched_with_subgroup(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 3);
    let push_var = push_var.unwrap_or(0);
    let w_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let in_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);
    let tok_tile = b.load_input_component(wid_vec, 1);

    let cols = b.load_push(push_var, 0);
    let rows = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);

    let c4 = b.const_u32(4);
    let tok_base = b.umul(tok_tile, c4);
    let row_ok = b.u_lt(row, rows);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(row_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c64 = b.const_u32(WORKGROUP_X);
        let f_zero = b.const_f32(0.0);
        let cols_p1 = b.uadd(cols, c1);
        let col_words = b.ushr(cols_p1, c1);
        let row_base = b.umul(row, col_words);
        let (tok_clamped, tok_in_bases) = clamp_four_token_act_bases(b, tok_base, tokens, cols);

        let acc_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc_vars {
            b.store_var(v, f_zero);
        }

        b.emit_for_range(lid, col_words, c64, |b, pair_idx| {
            let w_idx = b.uadd(row_base, pair_idx);
            let w_packed = b.load_sb_u32(w_buf, w_idx);
            let (w0, w1) = b.unpack_half_pair(w_packed);
            let c0_idx = b.ushl(pair_idx, c1);
            let c1_idx = b.uadd(c0_idx, c1);
            let has_hi = b.u_lt(c1_idx, cols);

            for (&in_base, &acc_var) in tok_in_bases.iter().zip(&acc_vars) {
                let x0_idx = b.uadd(in_base, c0_idx);
                let x0 = b.load_sb_f32(in_buf, x0_idx);
                let p0 = b.fmul_nc(w0, x0);
                let prev = b.load_var_f32(acc_var);
                let next = b.fadd_nc(prev, p0);
                b.store_var(acc_var, next);
            }
            b.emit_if(has_hi, |b| {
                for (&in_base, &acc_var) in tok_in_bases.iter().zip(&acc_vars) {
                    let x1_idx = b.uadd(in_base, c1_idx);
                    let x1 = b.load_sb_f32(in_buf, x1_idx);
                    let p1 = b.fmul_nc(w1, x1);
                    let prev = b.load_var_f32(acc_var);
                    let next = b.fadd_nc(prev, p1);
                    b.store_var(acc_var, next);
                }
            });
        });

        for (k, (&tk, &acc_var)) in tok_clamped.iter().zip(&acc_vars).enumerate() {
            if k > 0 && !b.uses_subgroup_shuffle() {
                b.workgroup_barrier();
            }
            let partial = b.load_var_f32(acc_var);
            let sum = emit_wg_reduce_64_val(b, wg_reduce, lid, partial, false);

            let is_t0 = b.u_eq(lid, c0);
            let valid = b.u_lt(tk, tokens);
            let write_ok = b.logical_and(is_t0, valid);
            b.emit_if(write_ok, |b| {
                let tok_out = b.umul(tk, rows);
                let out_idx = b.uadd(tok_out, row);
                b.store_sb_f32(out_buf, out_idx, sum);
            });
        }
    });

    b.finish()
}

/// Emits packed `F16` `LoRA` B accumulation SPIR-V 1.6 words (`UnpackHalf2x16`, coalesced `[rank, out_words]`).
///
/// Each invocation accumulates 2 adjacent output rows (`row0 = gid.x * 2`, `row1 = row0 + 1`).
/// Bindings: `0` read-only packed `b_weights` (`u32`, `[rank, out_features.div_ceil(2)]`),
/// `1` read-only `ranks` (`f32`, `[rank]`), `2` read-write `output` (`f32`, `[out_features]`).
/// Push constants (`3 × u32`): `[out_features, rank, scale_bits]`.
/// Dispatch: `(out_features.div_ceil(2).div_ceil(64), 1, 1)`.
#[must_use]
pub fn lora_b_accum_f16() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let b_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let ranks_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let pair_idx = b.load_input_component(gid, 0);
    let out_features = b.load_push(push_var, 0);
    let rank = b.load_push(push_var, 1);
    let scale_bits = b.load_push(push_var, 2);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let out_p1 = b.uadd(out_features, c1);
    let out_words = b.ushr(out_p1, c1);
    let in_bounds = b.u_lt(pair_idx, out_words);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let acc0 = b.local_f32_var();
        let acc1 = b.local_f32_var();
        b.store_var(acc0, f_zero);
        b.store_var(acc1, f_zero);

        b.emit_for_range(c0, rank, c1, |b, r| {
            let rank_base = b.umul(r, out_words);
            let b_idx = b.uadd(rank_base, pair_idx);
            let b_packed = b.load_sb_u32(b_buf, b_idx);
            let (b0, b1) = b.unpack_half_pair(b_packed);
            let rv = b.load_sb_f32(ranks_buf, r);

            let p0 = b.fmul_nc(b0, rv);
            let prev0 = b.load_var_f32(acc0);
            let n0 = b.fadd_nc(prev0, p0);
            b.store_var(acc0, n0);

            let p1 = b.fmul_nc(b1, rv);
            let prev1 = b.load_var_f32(acc1);
            let n1 = b.fadd_nc(prev1, p1);
            b.store_var(acc1, n1);
        });

        let row0 = b.ushl(pair_idx, c1);
        let row1 = b.uadd(row0, c1);
        let a0_val = b.load_var_f32(acc0);
        let s0 = b.fmul_nc(a0_val, scale);
        let cur0 = b.load_sb_f32(out_buf, row0);
        let sum0 = b.fadd_nc(cur0, s0);
        b.store_sb_f32(out_buf, row0, sum0);

        let has_row1 = b.u_lt(row1, out_features);
        b.emit_if(has_row1, |b| {
            let a1_val = b.load_var_f32(acc1);
            let s1 = b.fmul_nc(a1_val, scale);
            let cur1 = b.load_sb_f32(out_buf, row1);
            let sum1 = b.fadd_nc(cur1, s1);
            b.store_sb_f32(out_buf, row1, sum1);
        });
    });

    b.finish()
}

/// Emits batched 4-token packed `F16` `LoRA` B accumulation SPIR-V 1.6 words (`UnpackHalf2x16`, coalesced `[rank, out_words]`).
///
/// Bindings: `0` read-only packed `b_weights` (`u32`, `[rank, out_features.div_ceil(2)]`),
/// `1` read-only `ranks` (`f32`, `[tokens, rank]`), `2` read-write `output` (`f32`, `[tokens, out_features]`).
/// Push constants (`4 × u32`): `[out_features, rank, tokens, scale_bits]`.
/// Dispatch: `(out_features.div_ceil(2).div_ceil(64), tokens.div_ceil(4), 1)`.
#[must_use]
pub fn lora_b_accum_batched_f16() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 4);
    let push_var = push_var.unwrap_or(0);
    let b_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let ranks_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let pair_idx = b.load_input_component(gid, 0);
    let tok_tile = b.load_input_component(gid, 1);
    let out_features = b.load_push(push_var, 0);
    let rank = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let scale_bits = b.load_push(push_var, 3);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c4 = b.const_u32(4);
    let out_p1 = b.uadd(out_features, c1);
    let out_words = b.ushr(out_p1, c1);
    let tok_base = b.umul(tok_tile, c4);
    let pair_ok = b.u_lt(pair_idx, out_words);
    let tok_ok = b.u_lt(tok_base, tokens);
    let in_bounds = b.logical_and(pair_ok, tok_ok);

    b.emit_if(in_bounds, |b| {
        let f_zero = b.const_f32(0.0);
        let (tok_clamped, tok_rank_bases) = clamp_four_token_act_bases(b, tok_base, tokens, rank);

        let acc0_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        let acc1_vars = [
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
            b.local_f32_var(),
        ];
        for v in acc0_vars.into_iter().chain(acc1_vars) {
            b.store_var(v, f_zero);
        }

        b.emit_for_range(c0, rank, c1, |b, r| {
            let rank_base = b.umul(r, out_words);
            let b_idx = b.uadd(rank_base, pair_idx);
            let b_packed = b.load_sb_u32(b_buf, b_idx);
            let (b0, b1) = b.unpack_half_pair(b_packed);
            for ((&r_base, &a0), &a1) in tok_rank_bases.iter().zip(&acc0_vars).zip(&acc1_vars) {
                let r_idx = b.uadd(r_base, r);
                let rv = b.load_sb_f32(ranks_buf, r_idx);
                let p0 = b.fmul_nc(b0, rv);
                let prev0 = b.load_var_f32(a0);
                let n0 = b.fadd_nc(prev0, p0);
                b.store_var(a0, n0);
                let p1 = b.fmul_nc(b1, rv);
                let prev1 = b.load_var_f32(a1);
                let n1 = b.fadd_nc(prev1, p1);
                b.store_var(a1, n1);
            }
        });

        let row0 = b.ushl(pair_idx, c1);
        let row1 = b.uadd(row0, c1);
        let has_row1 = b.u_lt(row1, out_features);

        for ((&tk, &a0), &a1) in tok_clamped.iter().zip(&acc0_vars).zip(&acc1_vars) {
            let valid = b.u_lt(tk, tokens);
            b.emit_if(valid, |b| {
                let tok_out = b.umul(tk, out_features);
                let out0 = b.uadd(tok_out, row0);
                let a0_val = b.load_var_f32(a0);
                let s0 = b.fmul_nc(a0_val, scale);
                let cur0 = b.load_sb_f32(out_buf, out0);
                let sum0 = b.fadd_nc(cur0, s0);
                b.store_sb_f32(out_buf, out0, sum0);

                b.emit_if(has_row1, |b| {
                    let out1 = b.uadd(tok_out, row1);
                    let a1_val = b.load_var_f32(a1);
                    let s1 = b.fmul_nc(a1_val, scale);
                    let cur1 = b.load_sb_f32(out_buf, out1);
                    let sum1 = b.fadd_nc(cur1, s1);
                    b.store_sb_f32(out_buf, out1, sum1);
                });
            });
        }
    });

    b.finish()
}

/// Emits elementwise `F32` product SPIR-V 1.6 words (`out[i] = a[i] * b[i]`).
///
/// Bindings: `0` read-only `a` (`f32`), `1` read-only `b` (`f32`), `2` writable `out` (`f32`).
/// Push constants (`1 × u32`): `[len]`. Dispatch: `(len.div_ceil(64), 1, 1)`.
#[must_use]
pub fn mul_f32_elemwise() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 1);
    let push_var = push_var.unwrap_or(0);
    let a_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let b_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let len = b.load_push(push_var, 0);

    let in_bounds = b.u_lt(idx, len);
    b.emit_if(in_bounds, |b| {
        let av = b.load_sb_f32(a_buf, idx);
        let bv = b.load_sb_f32(b_buf, idx);
        let prod = b.fmul_nc(av, bv);
        b.store_sb_f32(out_buf, idx, prod);
    });

    b.finish()
}

/// Emits batched broadcast elementwise `F32` product SPIR-V 1.6 words (`out[t, i] = a[t, i] * b[i]`).
///
/// Broadcasts 1-token sign/scale vector `b` (`[len]`) across all `tokens` rows of `a` (`[tokens, len]`).
/// Bindings: `0` read-only `a` (`f32`), `1` read-only `b` (`f32`), `2` writable `out` (`f32`).
/// Push constants (`2 × u32`): `[len, tokens]`. Dispatch: `(len.div_ceil(64), tokens, 1)`.
#[must_use]
pub fn mul_f32_elemwise_batched() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let a_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let b_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let len = b.load_push(push_var, 0);
    let tokens = b.load_push(push_var, 1);

    let idx_ok = b.u_lt(idx, len);
    let tok_ok = b.u_lt(tok, tokens);
    let in_bounds = b.logical_and(idx_ok, tok_ok);
    b.emit_if(in_bounds, |b| {
        let tok_base = b.umul(tok, len);
        let full_idx = b.uadd(tok_base, idx);
        let av = b.load_sb_f32(a_buf, full_idx);
        let bv = b.load_sb_f32(b_buf, idx);
        let prod = b.fmul_nc(av, bv);
        b.store_sb_f32(out_buf, full_idx, prod);
    });

    b.finish()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shares `[repeat, key, d] -> [key, repeat, d]` permutation indexing across single-token and batched SPIR-V shaders."
)]
fn emit_permute_ssm_heads_elem(
    b: &mut ShaderBuilder,
    in_buf: u32,
    out_buf: u32,
    tok_base: u32,
    idx: u32,
    num_k_heads: u32,
    repetitions: u32,
    head_dim: u32,
) {
    let head_idx = b.udiv(idx, head_dim);
    let head_off = b.umul(head_idx, head_dim);
    let d = b.usub(idx, head_off);
    let repeat = b.udiv(head_idx, num_k_heads);
    let rep_k = b.umul(repeat, num_k_heads);
    let key = b.usub(head_idx, rep_k);
    let key_rep = b.umul(key, repetitions);
    let dst_head = b.uadd(key_rep, repeat);
    let dst_head_off = b.umul(dst_head, head_dim);
    let dst_idx = b.uadd(dst_head_off, d);
    let src_full = b.uadd(tok_base, idx);
    let dst_full = b.uadd(tok_base, dst_idx);
    let v = b.load_sb_f32(in_buf, src_full);
    b.store_sb_f32(out_buf, dst_full, v);
}

/// Emits grouped GDN SSM head permutation SPIR-V 1.6 words (`[repeat, key, d] -> [key, repeat, d]`).
///
/// Bindings: `0` read-only `in_f32` (`f32`), `1` writable `out_f32` (`f32`).
/// Push constants (`3 × u32`): `[num_k_heads, repetitions, head_dim]`.
/// Dispatch: `((num_k_heads * repetitions * head_dim).div_ceil(64), 1, 1)`.
#[must_use]
pub fn permute_ssm_heads_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let num_k_heads = b.load_push(push_var, 0);
    let repetitions = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);

    let c0 = b.const_u32(0);
    let kh_rep = b.umul(num_k_heads, repetitions);
    let total = b.umul(kh_rep, head_dim);
    let kh_ok = b.u_ne(num_k_heads, c0);
    let hd_ok = b.u_ne(head_dim, c0);
    let dims_ok = b.logical_and(kh_ok, hd_ok);
    let idx_ok = b.u_lt(idx, total);
    let in_bounds = b.logical_and(idx_ok, dims_ok);

    b.emit_if(in_bounds, |b| {
        emit_permute_ssm_heads_elem(
            b,
            in_buf,
            out_buf,
            c0,
            idx,
            num_k_heads,
            repetitions,
            head_dim,
        );
    });

    b.finish()
}

/// Emits batched multi-token grouped GDN SSM head permutation SPIR-V 1.6 words (`[tokens, repeat, key, d] -> [tokens, key, repeat, d]`).
///
/// Bindings: `0` read-only `in_f32` (`f32`), `1` writable `out_f32` (`f32`).
/// Push constants (`4 × u32`): `[num_k_heads, repetitions, head_dim, tokens]`.
/// Dispatch: `((num_k_heads * repetitions * head_dim).div_ceil(64), tokens, 1)`.
#[must_use]
pub fn permute_ssm_heads_batched_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 4);
    let push_var = push_var.unwrap_or(0);
    let in_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let tok = b.load_input_component(gid, 1);
    let num_k_heads = b.load_push(push_var, 0);
    let repetitions = b.load_push(push_var, 1);
    let head_dim = b.load_push(push_var, 2);
    let tokens = b.load_push(push_var, 3);

    let c0 = b.const_u32(0);
    let kh_rep = b.umul(num_k_heads, repetitions);
    let total = b.umul(kh_rep, head_dim);
    let kh_ok = b.u_ne(num_k_heads, c0);
    let hd_ok = b.u_ne(head_dim, c0);
    let dims_ok = b.logical_and(kh_ok, hd_ok);
    let idx_ok = b.u_lt(idx, total);
    let tok_ok = b.u_lt(tok, tokens);
    let it_ok = b.logical_and(idx_ok, tok_ok);
    let in_bounds = b.logical_and(it_ok, dims_ok);

    b.emit_if(in_bounds, |b| {
        let tok_base = b.umul(tok, total);
        emit_permute_ssm_heads_elem(
            b,
            in_buf,
            out_buf,
            tok_base,
            idx,
            num_k_heads,
            repetitions,
            head_dim,
        );
    });

    b.finish()
}

/// Emits contiguous `F32` slice copy SPIR-V 1.6 words (`dst[i] = src[src_offset + i]`).
///
/// Useful for extracting unaligned tensor sub-slices on GPU without violating Vulkan
/// `minStorageBufferOffsetAlignment`.
///
/// Bindings: `0` read-only `src` (`f32`), `1` writable `dst` (`f32`).
/// Push constants (`2 × u32`): `[src_offset, len]`. Dispatch: `(len.div_ceil(64), 1, 1)`.
#[must_use]
pub fn copy_slice_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 2);
    let push_var = push_var.unwrap_or(0);
    let src_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let dst_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let src_offset = b.load_push(push_var, 0);
    let len = b.load_push(push_var, 1);

    let in_bounds = b.u_lt(idx, len);
    b.emit_if(in_bounds, |b| {
        let src_idx = b.uadd(src_offset, idx);
        let v = b.load_sb_f32(src_buf, src_idx);
        b.store_sb_f32(dst_buf, idx, v);
    });

    b.finish()
}

/// Emits contiguous `F32` slice copy SPIR-V 1.6 words with both source and destination offsets
/// (`dst[dst_offset + i] = src[src_offset + i]`).
///
/// Bindings: `0` read-only `src` (`f32`), `1` writable `dst` (`f32`).
/// Push constants (`3 × u32`): `[src_offset, dst_offset, len]`. Dispatch: `(len.div_ceil(64), 1, 1)`.
#[must_use]
pub fn copy_slice_offset_f32() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 3);
    let push_var = push_var.unwrap_or(0);
    let src_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let dst_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let src_offset = b.load_push(push_var, 0);
    let dst_offset = b.load_push(push_var, 1);
    let len = b.load_push(push_var, 2);

    let in_bounds = b.u_lt(idx, len);
    b.emit_if(in_bounds, |b| {
        let src_idx = b.uadd(src_offset, idx);
        let dst_idx = b.uadd(dst_offset, idx);
        let v = b.load_sb_f32(src_buf, src_idx);
        b.store_sb_f32(dst_buf, dst_idx, v);
    });

    b.finish()
}

/// Emits Multi-Column-Register (`MCR`) coalesced `PQ2_0` × 4-plane `Q8_K` GEMV for small-`N`
/// speculative verification batches (`tokens in 1..=8`, `lpr_log2 in 0..=2`).
///
/// Each thread accumulates up to `8` token columns in register accumulators while scanning
/// strided blocks `lane_in_row, lane_in_row + lpr, ...` across `blocks_per_row`, adaptively
/// using `lpr = 1 << lpr_log2` (`1, 2, or 4`) lanes per output row.
///
/// Bindings: `0` read-only coalesced `PQ2` weights (`uvec4`), `1` read-only 4-plane `Q8_K` (`uvec4`),
/// `2` writable `output` (`f32`), `3` (optional `has_residual`) read-only `residual` (`f32`).
/// Push constants (`4 × u32`): `[rows, blocks_per_row, tokens, act_words_per_token]`.
/// Dispatch: `(rows.div_ceil(64 >> lpr_log2.min(2)), 1, 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "8-token register-resident MCR GEMV with adaptive lpr_log2 intra-workgroup reduction."
)]
pub fn pq2_q8k_verify_mcr_gemv(
    use_sdot: bool,
    fused: bool,
    has_residual: bool,
    lpr_log2: u32,
    max_tokens: u32,
) -> Vec<u32> {
    let lpr_log2 = lpr_log2.min(2);
    let lpr = 1_u32 << lpr_log2;
    let rows_per_wg = WORKGROUP_X >> lpr_log2;
    let max_tokens = if max_tokens <= 4 { 4_usize } else { 8_usize };
    let max_tokens_u32 = u32::try_from(max_tokens).unwrap_or(8);

    let (mut b, push_var) = ShaderBuilder::new(use_sdot, 4);
    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let act_buf = b.storage_buffer(1, ElemType::Uvec4, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);
    let res_buf = has_residual.then(|| b.storage_buffer(3, ElemType::F32, AccessMode::ReadOnly));
    let smem_red = (lpr > 1).then(|| b.workgroup_f32_array(WORKGROUP_X * max_tokens_u32));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let wg_x = b.load_input_component(wid_vec, 0);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let act_words_per_token = b.load_push(push_var, 3);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c6 = b.const_u32(6);
    let c9 = b.const_u32(9);
    let c63 = b.const_u32(63);
    let c136 = b.const_u32(136);
    let c_max_tok = b.const_u32(max_tokens_u32);
    let lpr_log2_c = b.const_u32(lpr_log2);
    let lpr_mask_c = b.const_u32(lpr - 1);
    let rows_per_wg_c = b.const_u32(rows_per_wg);
    let lpr_c = b.const_u32(lpr);

    let row_in_wg = b.ushr(lid, lpr_log2_c);
    let lane_in_row = b.uand(lid, lpr_mask_c);
    let wg_row_base = b.umul(wg_x, rows_per_wg_c);
    let row = b.uadd(wg_row_base, row_in_wg);
    let row_ok = b.u_lt(row, rows);
    let tok_pos = b.u_lt(c0, tokens);
    let in_bounds = b.logical_and(row_ok, tok_pos);

    let f_zero = b.const_f32(0.0);
    let acc_vars: Vec<u32> = (0..max_tokens)
        .map(|_| {
            let v = b.local_f32_var();
            b.store_var(v, f_zero);
            v
        })
        .collect();

    b.emit_if(in_bounds, |b| {
        let last_tok = b.usub(tokens, c1);
        let act_vecs_per_token = b.ushr(act_words_per_token, c2);
        let tok_act_vec_bases: Vec<u32> = (0..max_tokens)
            .map(|t| {
                let t_c = b.const_u32(u32::try_from(t).unwrap_or(0));
                let is_valid = b.u_lt(t_c, tokens);
                let clamped = b.select(b.u32_t, is_valid, t_c, last_tok);
                b.umul(clamped, act_vecs_per_token)
            })
            .collect();

        let rg = b.ushr(row, c6);
        let lane = b.uand(row, c63);
        let coords = coalesced_544_lane_coords(b, lane);
        let rg_tiles = b.umul(rg, blocks_per_row);
        let rg_vec_base = b.umul(rg_tiles, c136);

        b.emit_for_range(lane_in_row, blocks_per_row, lpr_c, |b, blk| {
            let w = load_pq2_weight_block(b, weights_buf, rg_vec_base, &coords, blk);
            let act_vec_off = b.umul(blk, c9);
            let act_blk_bases: Vec<u32> = tok_act_vec_bases
                .iter()
                .map(|&base| b.uadd(base, act_vec_off))
                .collect();
            let mut int_sums = vec![b.const_i32(0); max_tokens];

            for word_j in 0_u32..8 {
                let w_vec = if word_j < 4 { w.w_vec0 } else { w.w_vec1 };
                let pq_word = b.composite_extract(b.u32_t, w_vec, word_j % 4);
                let q = coalesced_pq2_unpack_4digits(b, pq_word);
                let p_off = b.const_u32(1 + word_j);
                for (t_idx, &a_base) in act_blk_bases.iter().enumerate() {
                    let p_idx = b.uadd(a_base, p_off);
                    let plane_vec = b.load_sb_uvec4(act_buf, p_idx);
                    int_sums[t_idx] =
                        dot_pq2_4digits_acc_vec(b, q, plane_vec, int_sums[t_idx], use_sdot);
                }
            }

            for ((&a_base, &int_sum), &av) in act_blk_bases.iter().zip(&int_sums).zip(&acc_vars) {
                let hdr_vec = b.load_sb_uvec4(act_buf, a_base);
                let act_scale_u32 = b.composite_extract(b.u32_t, hdr_vec, 0);
                let act_scale = b.bitcast(b.f32_t, act_scale_u32);
                let hsum_u32 = b.composite_extract(b.u32_t, hdr_vec, 1);
                let half_sum = b.bitcast(b.i32_t, hsum_u32);
                let corrected = b.isub(int_sum, half_sum);
                let float_dot = b.i32_to_f32(corrected);
                let d = b.fmul_nc(w.w_scale, act_scale);
                let prev = b.load_var_f32(av);
                let next = if fused {
                    b.fma(d, float_dot, prev)
                } else {
                    let contrib = b.fmul_nc(d, float_dot);
                    b.fadd_nc(prev, contrib)
                };
                b.store_var(av, next);
            }
        });
    });

    if let Some(smem) = smem_red {
        let smem_base = b.umul(lid, c_max_tok);
        for (t_idx, &av) in acc_vars.iter().enumerate() {
            let t_c = b.const_u32(u32::try_from(t_idx).unwrap_or(0));
            let s_idx = b.uadd(smem_base, t_c);
            let val = b.load_var_f32(av);
            b.store_wg_f32(smem, s_idx, val);
        }
        b.workgroup_barrier();

        let is_owner = b.u_eq(lane_in_row, c0);
        let write_ok = b.logical_and(in_bounds, is_owner);
        b.emit_if(write_ok, |b| {
            let tok_lt_max = b.u_lt(tokens, c_max_tok);
            let max_tok = b.select(b.u32_t, tok_lt_max, tokens, c_max_tok);
            b.emit_for_range(c0, max_tok, c1, |b, tok_i| {
                let sum_var = b.local_f32_var();
                b.store_var(sum_var, f_zero);
                b.emit_for_range(c0, lpr_c, c1, |b, lane_k| {
                    let lane_off = b.umul(lane_k, c_max_tok);
                    let src_base = b.uadd(smem_base, lane_off);
                    let src_idx = b.uadd(src_base, tok_i);
                    let part = b.load_wg_f32(smem, src_idx);
                    let prev = b.load_var_f32(sum_var);
                    let next = b.fadd_nc(prev, part);
                    b.store_var(sum_var, next);
                });
                let total = b.load_var_f32(sum_var);
                let tok_out = b.umul(tok_i, rows);
                let out_idx = b.uadd(tok_out, row);
                store_maybe_residual_f32(b, out_buf, res_buf, out_idx, total);
            });
        });
    } else {
        b.emit_if(in_bounds, |b| {
            let tok_lt_max = b.u_lt(tokens, c_max_tok);
            let tok_cap = b.select(b.u32_t, tok_lt_max, tokens, c_max_tok);
            for (t_idx, &av) in acc_vars.iter().enumerate() {
                let t_c = b.const_u32(u32::try_from(t_idx).unwrap_or(0));
                let t_active = b.u_lt(t_c, tok_cap);
                b.emit_if(t_active, |b| {
                    let tok_out = b.umul(t_c, rows);
                    let out_idx = b.uadd(tok_out, row);
                    let val = b.load_var_f32(av);
                    store_maybe_residual_f32(b, out_buf, res_buf, out_idx, val);
                });
            }
        });
    }

    b.finish()
}

/// Emits single-subgroup short-row `f32` softmax (`cols <= 64`, one row per `[64, 1, 1]` workgroup).
///
/// Uses wave64 subgroup shuffle reductions without workgroup barriers when `use_subgroup_shuffle` is true,
/// or a shared-memory reduction tree otherwise.
///
/// Bindings: `0` read-only `src` (`f32`), `1` writable `dst` (`f32`).
/// Push constants (`3 × u32`): `[rows, cols, scale_bits]`. Dispatch: `(rows, 1, 1)`.
#[must_use]
pub fn soft_max_short_f32(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 3);
    let push_var = push_var.unwrap_or(0);
    let src_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let dst_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);

    let rows = b.load_push(push_var, 0);
    let cols = b.load_push(push_var, 1);
    let scale_bits = b.load_push(push_var, 2);
    let scale = b.bitcast(b.f32_t, scale_bits);

    let c0 = b.const_u32(0);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let f_neg_inf = b.const_f32(-1e38_f32);

    let row_ok = b.u_lt(row, rows);
    let cols_pos = b.u_lt(c0, cols);
    let cols_fit = b.u_ge(c64, cols);
    let cols_ok = b.logical_and(cols_pos, cols_fit);
    let in_bounds = b.logical_and(row_ok, cols_ok);

    b.emit_if(in_bounds, |b| {
        let row_base = b.umul(row, cols);
        let lane_active = b.u_lt(lid, cols);
        let lane_slot = b.local_f32_var();
        b.store_var(lane_slot, f_neg_inf);
        b.emit_if(lane_active, |b| {
            let idx = b.uadd(row_base, lid);
            let raw = b.load_sb_f32(src_buf, idx);
            let scaled = b.fmul_nc(raw, scale);
            b.store_var(lane_slot, scaled);
        });
        let lane_val = b.load_var_f32(lane_slot);
        let row_max = emit_wg_reduce_64_val(b, wg_reduce, lid, lane_val, true);
        if !b.uses_subgroup_shuffle() {
            b.workgroup_barrier();
        }
        let shifted = b.fsub_nc(lane_val, row_max);
        let exp_raw = b.f_exp(shifted);
        let exp_val = b.select(b.f32_t, lane_active, exp_raw, f_zero);
        let row_sum = emit_wg_reduce_64_val(b, wg_reduce, lid, exp_val, false);
        let sum_pos = b.f_gt(row_sum, f_zero);
        let inv_raw = b.fdiv(f_one, row_sum);
        let inv_sum = b.select(b.f32_t, sum_pos, inv_raw, f_zero);

        b.emit_if(lane_active, |b| {
            let idx = b.uadd(row_base, lid);
            let prob = b.fmul_nc(exp_val, inv_sum);
            b.store_sb_f32(dst_buf, idx, prob);
        });
    });

    b.finish()
}

/// Emits single-subgroup short-row `f32` sum reduction (`cols <= 64`, one row per `[64, 1, 1]` workgroup).
///
/// Bindings: `0` read-only `src` (`f32`), `1` writable `dst` (`f32`).
/// Push constants (`2 × u32`): `[rows, cols]`. Dispatch: `(rows, 1, 1)`.
#[must_use]
pub fn sum_rows_short_f32(use_subgroup_shuffle: bool) -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new_with_subgroup(false, use_subgroup_shuffle, 2);
    let push_var = push_var.unwrap_or(0);
    let src_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let dst_buf = b.storage_buffer(1, ElemType::F32, AccessMode::ReadWrite);
    let wg_reduce = (!use_subgroup_shuffle).then(|| b.workgroup_f32_array(WORKGROUP_X));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let row = b.load_input_component(wid_vec, 0);

    let rows = b.load_push(push_var, 0);
    let cols = b.load_push(push_var, 1);

    let c0 = b.const_u32(0);
    let c64 = b.const_u32(WORKGROUP_X);
    let f_zero = b.const_f32(0.0);

    let row_ok = b.u_lt(row, rows);
    b.emit_if(row_ok, |b| {
        let row_base = b.umul(row, cols);
        let acc_var = b.local_f32_var();
        b.store_var(acc_var, f_zero);
        b.emit_for_range(lid, cols, c64, |b, k| {
            let idx = b.uadd(row_base, k);
            let val = b.load_sb_f32(src_buf, idx);
            let prev = b.load_var_f32(acc_var);
            let next = b.fadd_nc(prev, val);
            b.store_var(acc_var, next);
        });
        let local_sum = b.load_var_f32(acc_var);
        let total = emit_wg_reduce_64_val(b, wg_reduce, lid, local_sum, false);
        let is_t0 = b.u_eq(lid, c0);
        b.emit_if(is_t0, |b| {
            b.store_sb_f32(dst_buf, row, total);
        });
    });

    b.finish()
}

/// Emits `f32 -> row-major f16` B-matrix packer for [`pq2_q8k_gemm_coopmat_f16`].
///
/// Transposes/packs `src_f32[tokens, cols]` into zero-padded `dst_f16[k_padded, n_padded]`.
/// Bindings: `0` read-only `src_f32` (`f32`), `1` writable `dst_f16` (`f16`).
/// Push constants (`4 × u32`): `[tokens, cols, k_padded, n_padded]`.
/// Dispatch: `((k_padded * n_padded).div_ceil(64), 1, 1)`.
#[must_use]
pub fn pack_b_f16_coopmat() -> Vec<u32> {
    let (mut b, push_var) = ShaderBuilder::new(false, 4);
    b.enable_fp16_storage_and_arith();
    let push_var = push_var.unwrap_or(0);
    let src_buf = b.storage_buffer(0, ElemType::F32, AccessMode::ReadOnly);
    let dst_buf = b.storage_buffer(1, ElemType::F16, AccessMode::ReadWrite);

    let gid = b.global_invocation_id();
    let idx = b.load_input_component(gid, 0);
    let tokens = b.load_push(push_var, 0);
    let cols = b.load_push(push_var, 1);
    let k_padded = b.load_push(push_var, 2);
    let n_padded = b.load_push(push_var, 3);

    let total = b.umul(k_padded, n_padded);
    let c0 = b.const_u32(0);
    let np_pos = b.u_lt(c0, n_padded);
    let idx_ok = b.u_lt(idx, total);
    let in_bounds = b.logical_and(idx_ok, np_pos);
    let f_zero = b.const_f32(0.0);

    b.emit_if(in_bounds, |b| {
        let k = b.udiv(idx, n_padded);
        let qn = b.umul(k, n_padded);
        let n = b.usub(idx, qn);
        let k_ok = b.u_lt(k, cols);
        let n_ok = b.u_lt(n, tokens);
        let val_ok = b.logical_and(k_ok, n_ok);
        let out_var = b.local_f32_var();
        b.store_var(out_var, f_zero);
        b.emit_if(val_ok, |b| {
            let src_off = b.umul(n, cols);
            let src_idx = b.uadd(src_off, k);
            let v = b.load_sb_f32(src_buf, src_idx);
            b.store_var(out_var, v);
        });
        let f32_v = b.load_var_f32(out_var);
        let f16_v = b.f32_to_f16(f32_v);
        b.store_sb_f16(dst_buf, idx, f16_v);
    });

    b.finish()
}

/// Emits `VK_KHR_cooperative_matrix` `PQ2_0` × `f16` GEMM SPIR-V 1.6 words (`SPV_KHR_cooperative_matrix`).
///
/// Cooperatively loads and dequantizes all `m_tile × 128` `PQ2_0` weights across all 64 lanes
/// directly into `Workgroup` `f16` `smem_a` (stride `128`), concurrently stages the matching
/// `128 × n_tile` `f16` `B` sub-tile into `Workgroup` `smem_b` (stride `n_tile`), executes all
/// `128 / k_tile` `OpCooperativeMatrixMulAddKHR` substeps with zero inner barriers (2 barriers
/// total per 128-element K-block), stores `(m_tile × n_tile)` to `Workgroup` staging via
/// `OpCooperativeMatrixStoreKHR`, and scatters in-bounds elements to `out[tokens, rows]` (`f32`).
///
/// Uses bit shifts/masks instead of `OpUDiv` for power-of-two `n_tile` and fixed 8-word PQ2 rows.
///
/// Bindings: `0` read-only coalesced `PQ2` weights (`uvec4`), `1` read-only packed `B` (`f16`),
/// `2` writable `out` (`f32`).
/// Push constants (`5 × u32`): `[rows, blocks_per_row, tokens, k_padded, n_padded]`.
/// Dispatch: `(rows.div_ceil(m_tile), tokens.div_ceil(n_tile), 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Cooperatively stages full 128-K A/B f16 tiles in LDS and drives barrier-free CooperativeMatrix k-substeps."
)]
pub fn pq2_q8k_gemm_coopmat_f16(m_tile: u32, n_tile: u32, k_tile: u32, acc_f32: bool) -> Vec<u32> {
    let m_tile = m_tile.max(1);
    let n_tile = n_tile.max(1);
    let k_tile = k_tile.max(1);

    let (mut b, push_var) = ShaderBuilder::new(false, 5);
    b.enable_coopmat_khr();
    let f16_t = b.f16_type();
    let acc_elem_t = if acc_f32 { b.f32_t } else { f16_t };
    let a_coop_t = b.type_coop_matrix(
        f16_t,
        spirv::Scope::Subgroup,
        m_tile,
        k_tile,
        spirv::CooperativeMatrixUse::MatrixAKHR,
    );
    let b_coop_t = b.type_coop_matrix(
        f16_t,
        spirv::Scope::Subgroup,
        k_tile,
        n_tile,
        spirv::CooperativeMatrixUse::MatrixBKHR,
    );
    let c_coop_t = b.type_coop_matrix(
        acc_elem_t,
        spirv::Scope::Subgroup,
        m_tile,
        n_tile,
        spirv::CooperativeMatrixUse::MatrixAccumulatorKHR,
    );

    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::Uvec4, AccessMode::ReadOnly);
    let b_buf = b.storage_buffer(1, ElemType::F16, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_a = b.workgroup_f16_array(m_tile * 128);
    let smem_b = b.workgroup_f16_array(128 * n_tile);
    let smem_c_f32 = acc_f32.then(|| b.workgroup_f32_array(m_tile * n_tile));
    let smem_c_f16 = (!acc_f32).then(|| b.workgroup_f16_array(m_tile * n_tile));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let tile_m = b.load_input_component(wid_vec, 0);
    let tile_n = b.load_input_component(wid_vec, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let k_padded = b.load_push(push_var, 3);
    let n_padded = b.load_push(push_var, 4);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c6 = b.const_u32(6);
    let c7 = b.const_u32(7);
    let c63 = b.const_u32(63);
    let c64 = b.const_u32(WORKGROUP_X);
    let c128 = b.const_u32(128);
    let c136 = b.const_u32(136);
    let m_tile_c = b.const_u32(m_tile);
    let n_tile_c = b.const_u32(n_tile);
    let k_tile_c = b.const_u32(k_tile);
    let tile_mw_count = b.const_u32(m_tile * 8);
    let tile_kn_count = b.const_u32(128 * n_tile);
    let out_tile_area = b.const_u32(m_tile * n_tile);
    let n_pow2 = n_tile.is_power_of_two();
    let n_shift_c = b.const_u32(n_tile.trailing_zeros());
    let n_mask_c = b.const_u32(n_tile - 1);

    let f16_zero = b.const_f16_zero();
    let zero_scalar = if acc_f32 { b.const_f32(0.0) } else { f16_zero };
    let acc_var = b.local_coop_matrix_var(c_coop_t);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let f_neg_one = b.const_f32(-1.0);

    let m_base = b.umul(tile_m, m_tile_c);
    let n_base = b.umul(tile_n, n_tile_c);
    let m_ok = b.u_lt(m_base, rows);
    let n_ok = b.u_lt(n_base, tokens);
    let in_bounds = b.logical_and(m_ok, n_ok);

    b.emit_if(in_bounds, |b| {
        let init_mat = b.composite_construct(c_coop_t, &[zero_scalar]);
        b.store_var(acc_var, init_mat);
        let ptr_wg_f16_t = b.ptr_wg_f16();
        let ptr_wg_f32_t = b.ptr_wg_f32();

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            // Phase 1a: Cooperatively load and dequantize all `m_tile * 8` PQ2 words (16 elements
            // each) across all 64 lanes directly into `smem_a[m_tile * 128]` with zero intermediate
            // weight LDS and zero `OpUDiv`.
            b.emit_for_range(lid, tile_mw_count, c64, |b, mw_idx| {
                let m_rel = b.ushr(mw_idx, c3);
                let word_j = b.uand(mw_idx, c7);
                let m = b.uadd(m_base, m_rel);
                let a_row_base = b.ushl(m_rel, c7);
                let word_elem_off = b.ushl(word_j, c4);
                let a_word_base = b.uadd(a_row_base, word_elem_off);
                let row_ok = b.u_lt(m, rows);
                b.emit_if_else(
                    row_ok,
                    |b| {
                        let rg = b.ushr(m, c6);
                        let lane = b.uand(m, c63);
                        let coords = coalesced_544_lane_coords(b, lane);
                        let rg_tiles = b.umul(rg, blocks_per_row);
                        let rg_vec_base = b.umul(rg_tiles, c136);
                        let tile_vec_off = b.umul(blk, c136);
                        let tile_vec_base = b.uadd(rg_vec_base, tile_vec_off);

                        let scale_idx = b.uadd(tile_vec_base, coords.scale_vec_off);
                        let scale_vec = b.load_sb_uvec4(weights_buf, scale_idx);
                        let s_words = [
                            b.composite_extract(b.u32_t, scale_vec, 0),
                            b.composite_extract(b.u32_t, scale_vec, 1),
                            b.composite_extract(b.u32_t, scale_vec, 2),
                            b.composite_extract(b.u32_t, scale_vec, 3),
                        ];
                        let raw_pair = select_four_u32(b, coords.scale_comp, s_words);
                        let (s_ev, s_od) = b.unpack_half_pair(raw_pair);
                        let w_scale = b.select(b.f32_t, coords.is_odd, s_od, s_ev);

                        let hi_bit = b.uand(word_j, c4);
                        let is_hi = b.u_ne(hi_bit, c0);
                        let w_vec_off = b.select(b.u32_t, is_hi, coords.w1_off, coords.w0_off);
                        let w_idx = b.uadd(tile_vec_base, w_vec_off);
                        let w_vec = b.load_sb_uvec4(weights_buf, w_idx);
                        let w_words = [
                            b.composite_extract(b.u32_t, w_vec, 0),
                            b.composite_extract(b.u32_t, w_vec, 1),
                            b.composite_extract(b.u32_t, w_vec, 2),
                            b.composite_extract(b.u32_t, w_vec, 3),
                        ];
                        let w_comp = b.uand(word_j, c3);
                        let pq_word = select_four_u32(b, w_comp, w_words);

                        for sub_k in 0_u32..16 {
                            let shift = (sub_k / 4) * 8 + (sub_k % 4) * 2;
                            let shifted = if shift == 0 {
                                pq_word
                            } else {
                                let shift_c = b.const_u32(shift);
                                b.ushr(pq_word, shift_c)
                            };
                            let q2 = b.uand(shifted, c3);
                            let is_pos = b.u_eq(q2, c2);
                            let is_neg = b.u_eq(q2, c0);
                            let s0 = b.select(b.f32_t, is_pos, f_one, f_zero);
                            let trit = b.select(b.f32_t, is_neg, f_neg_one, s0);
                            let w_f32 = b.fmul_nc(trit, w_scale);
                            let w_f16 = b.f32_to_f16(w_f32);
                            let dst_idx = if sub_k == 0 {
                                a_word_base
                            } else {
                                let off_c = b.const_u32(sub_k);
                                b.uadd(a_word_base, off_c)
                            };
                            b.store_wg_f16(smem_a, dst_idx, w_f16);
                        }
                    },
                    |b| {
                        for sub_k in 0_u32..16 {
                            let dst_idx = if sub_k == 0 {
                                a_word_base
                            } else {
                                let off_c = b.const_u32(sub_k);
                                b.uadd(a_word_base, off_c)
                            };
                            b.store_wg_f16(smem_a, dst_idx, f16_zero);
                        }
                    },
                );
            });

            // Phase 1b: Cooperatively stage `B[blk*128 .. (blk+1)*128, n_base .. n_base+n_tile]`
            // into `smem_b[128 * n_tile]` in the same barrier epoch as Phase 1a.
            let blk_k_base = b.umul(blk, c128);
            b.emit_for_range(lid, tile_kn_count, c64, |b, kn_idx| {
                let (k_in_blk, n_rel) = if n_pow2 {
                    (b.ushr(kn_idx, n_shift_c), b.uand(kn_idx, n_mask_c))
                } else {
                    let row = b.udiv(kn_idx, n_tile_c);
                    let row_off = b.umul(row, n_tile_c);
                    (row, b.usub(kn_idx, row_off))
                };
                let k_global = b.uadd(blk_k_base, k_in_blk);
                let n_global = b.uadd(n_base, n_rel);
                let k_ok = b.u_lt(k_global, k_padded);
                let n_in_tok = b.u_lt(n_global, tokens);
                let load_ok = b.logical_and(k_ok, n_in_tok);
                b.emit_if_else(
                    load_ok,
                    |b| {
                        let b_row_off = b.umul(k_global, n_padded);
                        let b_idx = b.uadd(b_row_off, n_global);
                        let b_val = b.load_sb_f16(b_buf, b_idx);
                        b.store_wg_f16(smem_b, kn_idx, b_val);
                    },
                    |b| {
                        b.store_wg_f16(smem_b, kn_idx, f16_zero);
                    },
                );
            });

            // Barrier 1/2: make both `smem_a` and `smem_b` visible before all K-substeps.
            b.workgroup_barrier();

            // Phase 2: Run all `128 / k_tile` CooperativeMatrix MMA substeps purely from LDS
            // with zero inner barriers.
            b.emit_for_range(c0, c128, k_tile_c, |b, k_sub| {
                let ptr_a = b.wg_elem_ptr(ptr_wg_f16_t, smem_a, k_sub);
                let mat_a = b.coop_matrix_load(a_coop_t, ptr_a, c128);
                let b_smem_off = b.umul(k_sub, n_tile_c);
                let ptr_b = b.wg_elem_ptr(ptr_wg_f16_t, smem_b, b_smem_off);
                let mat_b = b.coop_matrix_load(b_coop_t, ptr_b, n_tile_c);
                let cur_c = b.load_var(c_coop_t, acc_var);
                let next_c = b.coop_matrix_mul_add(c_coop_t, mat_a, mat_b, cur_c);
                b.store_var(acc_var, next_c);
            });

            // Barrier 2/2: protect `smem_a` and `smem_b` before the next K-block overwrites them.
            b.workgroup_barrier();
        });

        let final_c = b.load_var(c_coop_t, acc_var);
        if let Some(smem_c) = smem_c_f32 {
            let ptr_c = b.wg_elem_ptr(ptr_wg_f32_t, smem_c, c0);
            b.coop_matrix_store(ptr_c, final_c, n_tile_c);
        } else if let Some(smem_c) = smem_c_f16 {
            let ptr_c = b.wg_elem_ptr(ptr_wg_f16_t, smem_c, c0);
            b.coop_matrix_store(ptr_c, final_c, n_tile_c);
        }
        b.workgroup_barrier();

        b.emit_for_range(lid, out_tile_area, c64, |b, mn_idx| {
            let (m_rel, n_rel) = if n_pow2 {
                (b.ushr(mn_idx, n_shift_c), b.uand(mn_idx, n_mask_c))
            } else {
                let row = b.udiv(mn_idx, n_tile_c);
                let row_off = b.umul(row, n_tile_c);
                (row, b.usub(mn_idx, row_off))
            };
            let m = b.uadd(m_base, m_rel);
            let n = b.uadd(n_base, n_rel);
            let r_ok = b.u_lt(m, rows);
            let t_ok = b.u_lt(n, tokens);
            let write_ok = b.logical_and(r_ok, t_ok);
            b.emit_if(write_ok, |b| {
                let val_f32 = if let Some(smem_c) = smem_c_f32 {
                    b.load_wg_f32(smem_c, mn_idx)
                } else {
                    let smem_c = smem_c_f16.unwrap_or(0);
                    let val_f16 = b.load_wg_f16(smem_c, mn_idx);
                    b.f16_to_f32(val_f16)
                };
                let tok_off = b.umul(n, rows);
                let out_idx = b.uadd(tok_off, m);
                b.store_sb_f32(out_buf, out_idx, val_f32);
            });
        });
    });

    b.finish()
}

/// Emits `VK_KHR_cooperative_matrix` `PTQ1_0` × `f16` GEMM SPIR-V 1.6 words (`SPV_KHR_cooperative_matrix`).
///
/// Cooperatively loads and unpacks base-3 `PTQ1_0` trits for all `m_tile × 128` weights directly
/// into `Workgroup` `f16` `smem_a` (stride `128`), concurrently stages the matching `128 × n_tile`
/// `f16` `B` sub-tile into `Workgroup` `smem_b` (stride `n_tile`), executes all `128 / k_tile`
/// `OpCooperativeMatrixMulAddKHR` substeps with zero inner barriers (2 barriers total per
/// 128-element K-block), stores `(m_tile × n_tile)` to `Workgroup` staging via
/// `OpCooperativeMatrixStoreKHR`, and scatters in-bounds elements to `out[tokens, rows]` (`f32`).
///
/// Bindings: `0` read-only coalesced `PTQ1_0` weights (`448` `u32`/block-tile), `1` read-only
/// packed `B` (`f16`), `2` writable `out` (`f32`).
/// Push constants (`5 × u32`): `[rows, blocks_per_row, tokens, k_padded, n_padded]`.
/// Dispatch: `(rows.div_ceil(m_tile), tokens.div_ceil(n_tile), 1)`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Cooperatively unpacks PTQ1_0 base-3 trits into LDS A/B f16 tiles and drives barrier-free CooperativeMatrix k-substeps."
)]
pub fn ptq1_q8_0_gemm_coopmat_f16(m_tile: u32, n_tile: u32, k_tile: u32, acc_f32: bool) -> Vec<u32> {
    let m_tile = m_tile.max(1);
    let n_tile = n_tile.max(1);
    let k_tile = k_tile.max(1);

    let (mut b, push_var) = ShaderBuilder::new(false, 5);
    b.enable_coopmat_khr();
    let f16_t = b.f16_type();
    let acc_elem_t = if acc_f32 { b.f32_t } else { f16_t };
    let a_coop_t = b.type_coop_matrix(
        f16_t,
        spirv::Scope::Subgroup,
        m_tile,
        k_tile,
        spirv::CooperativeMatrixUse::MatrixAKHR,
    );
    let b_coop_t = b.type_coop_matrix(
        f16_t,
        spirv::Scope::Subgroup,
        k_tile,
        n_tile,
        spirv::CooperativeMatrixUse::MatrixBKHR,
    );
    let c_coop_t = b.type_coop_matrix(
        acc_elem_t,
        spirv::Scope::Subgroup,
        m_tile,
        n_tile,
        spirv::CooperativeMatrixUse::MatrixAccumulatorKHR,
    );

    let push_var = push_var.unwrap_or(0);
    let weights_buf = b.storage_buffer(0, ElemType::U32, AccessMode::ReadOnly);
    let b_buf = b.storage_buffer(1, ElemType::F16, AccessMode::ReadOnly);
    let out_buf = b.storage_buffer(2, ElemType::F32, AccessMode::ReadWrite);

    let smem_a = b.workgroup_f16_array(m_tile * 128);
    let smem_b = b.workgroup_f16_array(128 * n_tile);
    let smem_c_f32 = acc_f32.then(|| b.workgroup_f32_array(m_tile * n_tile));
    let smem_c_f16 = (!acc_f32).then(|| b.workgroup_f16_array(m_tile * n_tile));

    let lid_vec = b.local_invocation_id();
    let wid_vec = b.workgroup_id();
    let lid = b.load_input_component(lid_vec, 0);
    let tile_m = b.load_input_component(wid_vec, 0);
    let tile_n = b.load_input_component(wid_vec, 1);

    let rows = b.load_push(push_var, 0);
    let blocks_per_row = b.load_push(push_var, 1);
    let tokens = b.load_push(push_var, 2);
    let k_padded = b.load_push(push_var, 3);
    let n_padded = b.load_push(push_var, 4);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c6 = b.const_u32(6);
    let c7 = b.const_u32(7);
    let c63 = b.const_u32(63);
    let c64 = b.const_u32(WORKGROUP_X);
    let c128 = b.const_u32(128);
    let c448 = b.const_u32(448);
    let m_tile_c = b.const_u32(m_tile);
    let n_tile_c = b.const_u32(n_tile);
    let k_tile_c = b.const_u32(k_tile);
    let tile_kn_count = b.const_u32(128 * n_tile);
    let out_tile_area = b.const_u32(m_tile * n_tile);
    let n_pow2 = n_tile.is_power_of_two();
    let n_shift_c = b.const_u32(n_tile.trailing_zeros());
    let n_mask_c = b.const_u32(n_tile - 1);

    let f16_zero = b.const_f16_zero();
    let zero_scalar = if acc_f32 { b.const_f32(0.0) } else { f16_zero };
    let acc_var = b.local_coop_matrix_var(c_coop_t);
    let f_zero = b.const_f32(0.0);
    let f_one = b.const_f32(1.0);
    let f_neg_one = b.const_f32(-1.0);

    let m_base = b.umul(tile_m, m_tile_c);
    let n_base = b.umul(tile_n, n_tile_c);
    let m_ok = b.u_lt(m_base, rows);
    let n_ok = b.u_lt(n_base, tokens);
    let in_bounds = b.logical_and(m_ok, n_ok);

    b.emit_if(in_bounds, |b| {
        let init_mat = b.composite_construct(c_coop_t, &[zero_scalar]);
        b.store_var(acc_var, init_mat);
        let ptr_wg_f16_t = b.ptr_wg_f16();
        let ptr_wg_f32_t = b.ptr_wg_f32();

        b.emit_for_range(c0, blocks_per_row, c1, |b, blk| {
            // Phase 1a: Cooperatively unpack base-3 PTQ1_0 rows directly into `smem_a[m_tile * 128]`.
            b.emit_for_range(lid, m_tile_c, c64, |b, m_rel| {
                let m = b.uadd(m_base, m_rel);
                let a_row_base = b.ushl(m_rel, c7);
                let row_ok = b.u_lt(m, rows);
                b.emit_if_else(
                    row_ok,
                    |b| {
                        let rg = b.ushr(m, c6);
                        let lane = b.uand(m, c63);
                        let rg_tiles = b.umul(rg, blocks_per_row);
                        let rg_base = b.umul(rg_tiles, c448);
                        let blk_off = b.umul(blk, c448);
                        let tile_base = b.uadd(rg_base, blk_off);
                        let wbase = b.uadd(tile_base, lane);
                        let w_words = load_ptq1_uvec4_weight_words(b, weights_buf, wbase);
                        let _ = stream_ptq1_block_by_index(
                            b,
                            |_, j| w_words[j],
                            |b, word_idx, packed_trits, w_scale| {
                                for byte_i in 0_u32..4 {
                                    let shift = byte_i * 8;
                                    let shifted = if shift == 0 {
                                        packed_trits
                                    } else {
                                        let shift_c = b.const_u32(shift);
                                        b.ushr(packed_trits, shift_c)
                                    };
                                    let q2 = b.uand(shifted, c3);
                                    let is_pos = b.u_eq(q2, c2);
                                    let is_neg = b.u_eq(q2, c0);
                                    let s0 = b.select(b.f32_t, is_pos, f_one, f_zero);
                                    let trit = b.select(b.f32_t, is_neg, f_neg_one, s0);
                                    let w_f32 = b.fmul_nc(trit, w_scale);
                                    let w_f16 = b.f32_to_f16(w_f32);
                                    let elem_off =
                                        u32::try_from(word_idx * 4).unwrap_or(0) + byte_i;
                                    let dst_idx = if elem_off == 0 {
                                        a_row_base
                                    } else {
                                        let off_c = b.const_u32(elem_off);
                                        b.uadd(a_row_base, off_c)
                                    };
                                    b.store_wg_f16(smem_a, dst_idx, w_f16);
                                }
                            },
                        );
                    },
                    |b| {
                        b.emit_for_range(c0, c128, c1, |b, sub_k| {
                            let dst_idx = b.uadd(a_row_base, sub_k);
                            b.store_wg_f16(smem_a, dst_idx, f16_zero);
                        });
                    },
                );
            });

            // Phase 1b: Stage `B[blk*128 .. (blk+1)*128, n_base .. n_base+n_tile]` into `smem_b`.
            let blk_k_base = b.umul(blk, c128);
            b.emit_for_range(lid, tile_kn_count, c64, |b, kn_idx| {
                let (k_in_blk, n_rel) = if n_pow2 {
                    (b.ushr(kn_idx, n_shift_c), b.uand(kn_idx, n_mask_c))
                } else {
                    let row = b.udiv(kn_idx, n_tile_c);
                    let row_off = b.umul(row, n_tile_c);
                    (row, b.usub(kn_idx, row_off))
                };
                let k_global = b.uadd(blk_k_base, k_in_blk);
                let n_global = b.uadd(n_base, n_rel);
                let k_ok = b.u_lt(k_global, k_padded);
                let n_in_tok = b.u_lt(n_global, tokens);
                let load_ok = b.logical_and(k_ok, n_in_tok);
                b.emit_if_else(
                    load_ok,
                    |b| {
                        let b_row_off = b.umul(k_global, n_padded);
                        let b_idx = b.uadd(b_row_off, n_global);
                        let b_val = b.load_sb_f16(b_buf, b_idx);
                        b.store_wg_f16(smem_b, kn_idx, b_val);
                    },
                    |b| {
                        b.store_wg_f16(smem_b, kn_idx, f16_zero);
                    },
                );
            });

            b.workgroup_barrier();

            // Phase 2: Barrier-free CooperativeMatrix MMA substeps over the 128-element K-block.
            b.emit_for_range(c0, c128, k_tile_c, |b, k_sub| {
                let ptr_a = b.wg_elem_ptr(ptr_wg_f16_t, smem_a, k_sub);
                let mat_a = b.coop_matrix_load(a_coop_t, ptr_a, c128);
                let b_smem_off = b.umul(k_sub, n_tile_c);
                let ptr_b = b.wg_elem_ptr(ptr_wg_f16_t, smem_b, b_smem_off);
                let mat_b = b.coop_matrix_load(b_coop_t, ptr_b, n_tile_c);
                let cur_c = b.load_var(c_coop_t, acc_var);
                let next_c = b.coop_matrix_mul_add(c_coop_t, mat_a, mat_b, cur_c);
                b.store_var(acc_var, next_c);
            });

            b.workgroup_barrier();
        });

        let final_c = b.load_var(c_coop_t, acc_var);
        if let Some(smem_c) = smem_c_f32 {
            let ptr_c = b.wg_elem_ptr(ptr_wg_f32_t, smem_c, c0);
            b.coop_matrix_store(ptr_c, final_c, n_tile_c);
        } else if let Some(smem_c) = smem_c_f16 {
            let ptr_c = b.wg_elem_ptr(ptr_wg_f16_t, smem_c, c0);
            b.coop_matrix_store(ptr_c, final_c, n_tile_c);
        }
        b.workgroup_barrier();

        b.emit_for_range(lid, out_tile_area, c64, |b, mn_idx| {
            let (m_rel, n_rel) = if n_pow2 {
                (b.ushr(mn_idx, n_shift_c), b.uand(mn_idx, n_mask_c))
            } else {
                let row = b.udiv(mn_idx, n_tile_c);
                let row_off = b.umul(row, n_tile_c);
                (row, b.usub(mn_idx, row_off))
            };
            let m = b.uadd(m_base, m_rel);
            let n = b.uadd(n_base, n_rel);
            let r_ok = b.u_lt(m, rows);
            let t_ok = b.u_lt(n, tokens);
            let write_ok = b.logical_and(r_ok, t_ok);
            b.emit_if(write_ok, |b| {
                let val_f32 = if let Some(smem_c) = smem_c_f32 {
                    b.load_wg_f32(smem_c, mn_idx)
                } else {
                    let smem_c = smem_c_f16.unwrap_or(0);
                    let val_f16 = b.load_wg_f16(smem_c, mn_idx);
                    b.f16_to_f32(val_f16)
                };
                let tok_off = b.umul(n, rows);
                let out_idx = b.uadd(tok_off, m);
                b.store_sb_f32(out_buf, out_idx, val_f32);
            });
        });
    });

    b.finish()
}

fn decode_spirv_string(words: &[u32]) -> Result<String, Error> {
    let mut bytes = Vec::new();
    for &word in words {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return String::from_utf8(bytes).map_err(|_| {
                    Error::InvalidInput("SPIR-V literal string is not valid UTF-8".to_owned())
                });
            }
            bytes.push(byte);
        }
    }
    Err(Error::InvalidInput(
        "unterminated SPIR-V literal string".to_owned(),
    ))
}

/// Validates an emitted SPIR-V 1.6 compute module structurally.
///
/// Checks section ordering, ID bounds, balanced labels/terminators, entry-point interface
/// completeness, and `OpSDot`/portable capability hygiene.
///
/// # Errors
/// Returns [`Error::InvalidInput`] describing the structural or capability violation.
#[expect(
    clippy::too_many_lines,
    reason = "Single-pass SPIR-V 1.6 structural validator checking headers, sections, IDs, blocks, and capabilities."
)]
pub fn validate_spirv_module(words: &[u32], expected_sdot: Option<bool>) -> Result<(), Error> {
    if words.len() < 5 {
        return Err(Error::InvalidInput(
            "SPIR-V module shorter than 5-word header".to_owned(),
        ));
    }
    if words[0] != spirv::MAGIC_NUMBER {
        return Err(Error::InvalidInput(format!(
            "invalid SPIR-V magic 0x{:08x}",
            words[0]
        )));
    }
    if words[1] != SPIRV_VERSION_1_6 {
        return Err(Error::InvalidInput(format!(
            "invalid SPIR-V version 0x{:08x}, expected 1.6 (0x{SPIRV_VERSION_1_6:08x})",
            words[1]
        )));
    }
    let bound = words[3];
    if bound <= 1 {
        return Err(Error::InvalidInput(format!(
            "invalid SPIR-V ID bound {bound}"
        )));
    }
    if words[4] != 0 {
        return Err(Error::InvalidInput(format!(
            "non-zero SPIR-V reserved schema word 0x{:08x}",
            words[4]
        )));
    }

    let check_id = |id: u32, ctx: &str| -> Result<(), Error> {
        if id == 0 || id >= bound {
            Err(Error::InvalidInput(format!(
                "SPIR-V ID {id} out of bound 1..{bound} in {ctx}"
            )))
        } else {
            Ok(())
        }
    };

    let mut offset = 5_usize;
    let mut max_section = 0_u8;
    let mut in_function = false;
    let mut in_block = false;
    let mut seen_first_block_non_var = false;
    let mut seen_merge = false;
    let mut function_depth = 0_usize;

    let mut result_ids = BTreeSet::new();
    let mut capabilities = BTreeSet::new();
    let mut extensions = BTreeSet::new();
    let mut type_ptr_storage_classes: BTreeMap<u32, Option<spirv::StorageClass>> = BTreeMap::new();
    let mut ptr_storage_classes: BTreeMap<u32, Option<spirv::StorageClass>> = BTreeMap::new();
    let mut entry_interface = Vec::new();
    let mut global_vars = Vec::new();
    let mut function_vars = Vec::new();
    let mut func_labels = BTreeSet::new();
    let mut func_branch_targets = Vec::new();
    let mut func_phi_preds = Vec::new();
    let mut has_memory_model = false;
    let mut memory_model_kind: Option<spirv::MemoryModel> = None;
    let mut has_entry_point = false;
    let mut has_exec_mode = false;
    let mut has_sdot = false;
    let mut has_group_shuffle = false;
    let mut has_coopmat = false;
    let mut last_opcode: Option<spirv::Op> = None;
    let non_private_mask = spirv::MemoryAccess::NON_PRIVATE_POINTER.bits();

    while offset < words.len() {
        let header = words[offset];
        let wc = usize::try_from(header >> 16).unwrap_or(0);
        if wc == 0 || offset + wc > words.len() {
            return Err(Error::InvalidInput(format!(
                "invalid SPIR-V instruction word count {wc} at offset {offset}"
            )));
        }
        let op_word = header & 0xFFFF;
        let op = spirv::Op::from_u32(op_word).ok_or_else(|| {
            Error::InvalidInput(format!(
                "unknown SPIR-V opcode {op_word} at offset {offset}"
            ))
        })?;
        let ops = &words[offset + 1..offset + wc];
        last_opcode = Some(op);

        let section = match op {
            spirv::Op::Capability => 1,
            spirv::Op::Extension => 2,
            spirv::Op::ExtInstImport => 3,
            spirv::Op::MemoryModel => 4,
            spirv::Op::EntryPoint => 5,
            spirv::Op::ExecutionMode => 6,
            spirv::Op::Decorate | spirv::Op::MemberDecorate => 7,
            spirv::Op::TypeVoid
            | spirv::Op::TypeBool
            | spirv::Op::TypeInt
            | spirv::Op::TypeFloat
            | spirv::Op::TypeVector
            | spirv::Op::TypeMatrix
            | spirv::Op::TypeImage
            | spirv::Op::TypeSampler
            | spirv::Op::TypeSampledImage
            | spirv::Op::TypeArray
            | spirv::Op::TypeRuntimeArray
            | spirv::Op::TypeStruct
            | spirv::Op::TypeOpaque
            | spirv::Op::TypePointer
            | spirv::Op::TypeFunction
            | spirv::Op::TypeCooperativeMatrixKHR
            | spirv::Op::Constant => 8,
            spirv::Op::Variable if !in_function => 8,
            _ => 9,
        };
        if section < max_section {
            return Err(Error::InvalidInput(format!(
                "SPIR-V section order violation: opcode {op_word} (section {section}) after section {max_section}"
            )));
        }
        max_section = section;

        let mut register_result = |id: u32, ctx: &str| -> Result<(), Error> {
            check_id(id, ctx)?;
            if !result_ids.insert(id) {
                return Err(Error::InvalidInput(format!(
                    "duplicate SPIR-V result ID {id} in {ctx}"
                )));
            }
            Ok(())
        };

        if in_function {
            if op == spirv::Op::FunctionEnd {
                if in_block {
                    return Err(Error::InvalidInput(
                        "unterminated SPIR-V basic block before OpFunctionEnd".to_owned(),
                    ));
                }
                for tgt in &func_branch_targets {
                    if !func_labels.contains(tgt) {
                        return Err(Error::InvalidInput(format!(
                            "SPIR-V branch/merge references unknown label {tgt}"
                        )));
                    }
                }
                func_branch_targets.clear();
                for pred in &func_phi_preds {
                    if !func_labels.contains(pred) {
                        return Err(Error::InvalidInput(format!(
                            "SPIR-V OpPhi references unknown predecessor label {pred}"
                        )));
                    }
                }
                func_phi_preds.clear();
                func_labels.clear();
                in_function = false;
                function_depth += 1;
                offset += wc;
                continue;
            }
            if op == spirv::Op::Label {
                if in_block || seen_merge {
                    return Err(Error::InvalidInput(
                        "SPIR-V OpLabel encountered inside unterminated block".to_owned(),
                    ));
                }
                let lbl = *ops
                    .first()
                    .ok_or_else(|| Error::InvalidInput("OpLabel missing ID".to_owned()))?;
                register_result(lbl, "OpLabel")?;
                func_labels.insert(lbl);
                in_block = true;
                offset += wc;
                continue;
            }
            if !in_block {
                return Err(Error::InvalidInput(format!(
                    "SPIR-V instruction {op_word} outside basic block inside function"
                )));
            }
            if seen_merge && !matches!(op, spirv::Op::BranchConditional | spirv::Op::Branch) {
                return Err(Error::InvalidInput(format!(
                    "SPIR-V merge instruction must immediately precede branch, got {op_word}"
                )));
            }
            if op != spirv::Op::Variable {
                seen_first_block_non_var = true;
            } else if seen_first_block_non_var {
                return Err(Error::InvalidInput(
                    "function-scoped OpVariable must appear in entry block before other ops"
                        .to_owned(),
                ));
            }
        }

        match op {
            spirv::Op::Capability => {
                let cap_word = *ops.first().ok_or_else(|| {
                    Error::InvalidInput("OpCapability missing operand".to_owned())
                })?;
                let cap = spirv::Capability::from_u32(cap_word).ok_or_else(|| {
                    Error::InvalidInput(format!("unknown SPIR-V capability {cap_word}"))
                })?;
                if matches!(cap, spirv::Capability::Float64 | spirv::Capability::Int64) {
                    return Err(Error::InvalidInput(format!(
                        "forbidden non-portable SPIR-V capability {cap_word}"
                    )));
                }
                capabilities.insert(cap);
            }
            spirv::Op::Extension => {
                let name = decode_spirv_string(ops)?;
                if name != "SPV_KHR_cooperative_matrix" {
                    return Err(Error::InvalidInput(format!(
                        "unsupported SPIR-V OpExtension `{name}`"
                    )));
                }
                extensions.insert(name);
            }
            spirv::Op::ExtInstImport => {
                let res = *ops.first().ok_or_else(|| {
                    Error::InvalidInput("OpExtInstImport missing result".to_owned())
                })?;
                register_result(res, "OpExtInstImport")?;
            }
            spirv::Op::MemoryModel => {
                has_memory_model = true;
                let addressing = ops
                    .first()
                    .copied()
                    .and_then(spirv::AddressingModel::from_u32);
                let model = ops.get(1).copied().and_then(spirv::MemoryModel::from_u32);
                if ops.len() != 2
                    || addressing != Some(spirv::AddressingModel::Logical)
                    || !matches!(
                        model,
                        Some(spirv::MemoryModel::GLSL450 | spirv::MemoryModel::Vulkan)
                    )
                {
                    return Err(Error::InvalidInput(
                        "unexpected SPIR-V OpMemoryModel addressing/memory model".to_owned(),
                    ));
                }
                memory_model_kind = model;
            }
            spirv::Op::EntryPoint => {
                has_entry_point = true;
                if ops.len() < 3
                    || spirv::ExecutionModel::from_u32(ops[0])
                        != Some(spirv::ExecutionModel::GLCompute)
                {
                    return Err(Error::InvalidInput(
                        "invalid OpEntryPoint execution model or operands".to_owned(),
                    ));
                }
                check_id(ops[1], "OpEntryPoint fn")?;
                let mut idx = 2_usize;
                while idx < ops.len() {
                    let word = ops[idx];
                    idx += 1;
                    if word.to_le_bytes().contains(&0) {
                        break;
                    }
                }
                for &iface_id in &ops[idx..] {
                    check_id(iface_id, "OpEntryPoint interface")?;
                    entry_interface.push(iface_id);
                }
            }
            spirv::Op::ExecutionMode => {
                has_exec_mode = true;
                let fn_id = *ops
                    .first()
                    .ok_or_else(|| Error::InvalidInput("OpExecutionMode missing fn".to_owned()))?;
                check_id(fn_id, "OpExecutionMode")?;
                if ops.get(1).copied().and_then(spirv::ExecutionMode::from_u32)
                    == Some(spirv::ExecutionMode::LocalSize)
                {
                    if ops.len() < 5 || ops[2] == 0 || ops[3] == 0 || ops[4] == 0 {
                        return Err(Error::InvalidInput(
                            "invalid LocalSize execution mode extents".to_owned(),
                        ));
                    }
                    let invocations = ops[2].saturating_mul(ops[3]).saturating_mul(ops[4]);
                    if invocations > 1024 {
                        return Err(Error::InvalidInput(format!(
                            "LocalSize workgroup invocations {invocations} exceed 1024"
                        )));
                    }
                }
            }
            spirv::Op::Decorate | spirv::Op::MemberDecorate => {
                let target = *ops
                    .first()
                    .ok_or_else(|| Error::InvalidInput("OpDecorate missing target".to_owned()))?;
                check_id(target, "OpDecorate")?;
            }
            spirv::Op::TypeVoid
            | spirv::Op::TypeBool
            | spirv::Op::TypeInt
            | spirv::Op::TypeFloat => {
                let res = *ops
                    .first()
                    .ok_or_else(|| Error::InvalidInput("type opcode missing result".to_owned()))?;
                register_result(res, "primitive type")?;
            }
            spirv::Op::TypeVector => {
                if ops.len() < 3 {
                    return Err(Error::InvalidInput("OpTypeVector truncated".to_owned()));
                }
                register_result(ops[0], "OpTypeVector")?;
                check_id(ops[1], "OpTypeVector element")?;
            }
            spirv::Op::TypeArray
            | spirv::Op::TypeRuntimeArray
            | spirv::Op::TypeStruct
            | spirv::Op::TypeFunction => {
                let res = *ops
                    .first()
                    .ok_or_else(|| Error::InvalidInput("composite type missing id".to_owned()))?;
                register_result(res, "composite type")?;
                for &id in &ops[1..] {
                    check_id(id, "composite type operand")?;
                }
            }
            spirv::Op::TypeCooperativeMatrixKHR => {
                if ops.len() != 6 {
                    return Err(Error::InvalidInput(
                        "OpTypeCooperativeMatrixKHR arity invalid".to_owned(),
                    ));
                }
                has_coopmat = true;
                register_result(ops[0], "OpTypeCooperativeMatrixKHR")?;
                for &id in &ops[1..6] {
                    check_id(id, "OpTypeCooperativeMatrixKHR operand")?;
                }
            }
            spirv::Op::CooperativeMatrixLoadKHR => {
                if ops.len() < 4 || ops.len() > 6 {
                    return Err(Error::InvalidInput(
                        "OpCooperativeMatrixLoadKHR arity invalid".to_owned(),
                    ));
                }
                has_coopmat = true;
                check_id(ops[0], "OpCooperativeMatrixLoadKHR type")?;
                register_result(ops[1], "OpCooperativeMatrixLoadKHR")?;
                check_id(ops[2], "OpCooperativeMatrixLoadKHR ptr")?;
                check_id(ops[3], "OpCooperativeMatrixLoadKHR layout")?;
                if let Some(&stride_id) = ops.get(4) {
                    check_id(stride_id, "OpCooperativeMatrixLoadKHR stride")?;
                }
                if memory_model_kind == Some(spirv::MemoryModel::Vulkan)
                    && ops
                        .get(5)
                        .is_none_or(|&mask| (mask & non_private_mask) == 0)
                {
                    return Err(Error::InvalidInput(
                        "OpCooperativeMatrixLoadKHR under VulkanMemoryModel missing NonPrivatePointer"
                            .to_owned(),
                    ));
                }
            }
            spirv::Op::CooperativeMatrixStoreKHR => {
                if ops.len() < 3 || ops.len() > 5 {
                    return Err(Error::InvalidInput(
                        "OpCooperativeMatrixStoreKHR arity invalid".to_owned(),
                    ));
                }
                has_coopmat = true;
                check_id(ops[0], "OpCooperativeMatrixStoreKHR ptr")?;
                check_id(ops[1], "OpCooperativeMatrixStoreKHR obj")?;
                check_id(ops[2], "OpCooperativeMatrixStoreKHR layout")?;
                if let Some(&stride_id) = ops.get(3) {
                    check_id(stride_id, "OpCooperativeMatrixStoreKHR stride")?;
                }
                if memory_model_kind == Some(spirv::MemoryModel::Vulkan)
                    && ops
                        .get(4)
                        .is_none_or(|&mask| (mask & non_private_mask) == 0)
                {
                    return Err(Error::InvalidInput(
                        "OpCooperativeMatrixStoreKHR under VulkanMemoryModel missing NonPrivatePointer"
                            .to_owned(),
                    ));
                }
            }
            spirv::Op::CooperativeMatrixMulAddKHR => {
                if ops.len() < 5 || ops.len() > 6 {
                    return Err(Error::InvalidInput(
                        "OpCooperativeMatrixMulAddKHR arity invalid".to_owned(),
                    ));
                }
                has_coopmat = true;
                check_id(ops[0], "OpCooperativeMatrixMulAddKHR type")?;
                register_result(ops[1], "OpCooperativeMatrixMulAddKHR")?;
                check_id(ops[2], "OpCooperativeMatrixMulAddKHR a")?;
                check_id(ops[3], "OpCooperativeMatrixMulAddKHR b")?;
                check_id(ops[4], "OpCooperativeMatrixMulAddKHR c")?;
            }
            spirv::Op::CooperativeMatrixLengthKHR => {
                if ops.len() != 3 {
                    return Err(Error::InvalidInput(
                        "OpCooperativeMatrixLengthKHR arity invalid".to_owned(),
                    ));
                }
                has_coopmat = true;
                check_id(ops[0], "OpCooperativeMatrixLengthKHR type")?;
                register_result(ops[1], "OpCooperativeMatrixLengthKHR")?;
                check_id(ops[2], "OpCooperativeMatrixLengthKHR mat_t")?;
            }
            spirv::Op::TypePointer => {
                if ops.len() < 3 {
                    return Err(Error::InvalidInput("OpTypePointer truncated".to_owned()));
                }
                register_result(ops[0], "OpTypePointer")?;
                type_ptr_storage_classes.insert(ops[0], spirv::StorageClass::from_u32(ops[1]));
                check_id(ops[2], "OpTypePointer pointee")?;
            }
            spirv::Op::Constant => {
                if ops.len() < 3 {
                    return Err(Error::InvalidInput("OpConstant truncated".to_owned()));
                }
                check_id(ops[0], "OpConstant type")?;
                register_result(ops[1], "OpConstant")?;
            }
            spirv::Op::Variable => {
                if ops.len() < 3 {
                    return Err(Error::InvalidInput("OpVariable truncated".to_owned()));
                }
                check_id(ops[0], "OpVariable type")?;
                register_result(ops[1], "OpVariable")?;
                let sc = spirv::StorageClass::from_u32(ops[2]);
                ptr_storage_classes.insert(ops[1], sc);
                if sc == Some(spirv::StorageClass::Function) {
                    if !in_function {
                        return Err(Error::InvalidInput(
                            "Function-scoped OpVariable outside function".to_owned(),
                        ));
                    }
                    function_vars.push(ops[1]);
                } else {
                    if in_function {
                        return Err(Error::InvalidInput(
                            "non-Function OpVariable inside function".to_owned(),
                        ));
                    }
                    global_vars.push(ops[1]);
                }
                if let Some(&init_id) = ops.get(3) {
                    check_id(init_id, "OpVariable initializer")?;
                }
            }
            spirv::Op::Function => {
                if in_function || ops.len() < 4 {
                    return Err(Error::InvalidInput("malformed OpFunction".to_owned()));
                }
                check_id(ops[0], "OpFunction ret type")?;
                register_result(ops[1], "OpFunction")?;
                check_id(ops[3], "OpFunction type")?;
                in_function = true;
                in_block = false;
                seen_first_block_non_var = false;
                seen_merge = false;
            }
            spirv::Op::ExtInst => {
                if ops.len() < 4 {
                    return Err(Error::InvalidInput("OpExtInst truncated".to_owned()));
                }
                check_id(ops[0], "OpExtInst type")?;
                register_result(ops[1], "OpExtInst")?;
                check_id(ops[2], "OpExtInst import")?;
                for &arg_id in &ops[4..] {
                    check_id(arg_id, "OpExtInst arg")?;
                }
            }
            spirv::Op::CompositeExtract => {
                if ops.len() < 4 {
                    return Err(Error::InvalidInput(
                        "OpCompositeExtract truncated".to_owned(),
                    ));
                }
                check_id(ops[0], "OpCompositeExtract type")?;
                register_result(ops[1], "OpCompositeExtract")?;
                check_id(ops[2], "OpCompositeExtract composite")?;
            }
            spirv::Op::SDot => {
                if ops.len() < 5 {
                    return Err(Error::InvalidInput("OpSDot truncated".to_owned()));
                }
                has_sdot = true;
                check_id(ops[0], "OpSDot type")?;
                register_result(ops[1], "OpSDot")?;
                check_id(ops[2], "OpSDot vec1")?;
                check_id(ops[3], "OpSDot vec2")?;
            }
            spirv::Op::GroupNonUniformShuffle | spirv::Op::GroupNonUniformShuffleXor => {
                if ops.len() != 5 {
                    return Err(Error::InvalidInput(
                        "OpGroupNonUniformShuffle* arity invalid".to_owned(),
                    ));
                }
                has_group_shuffle = true;
                check_id(ops[0], "OpGroupNonUniformShuffle* type")?;
                register_result(ops[1], "OpGroupNonUniformShuffle*")?;
                check_id(ops[2], "OpGroupNonUniformShuffle* scope")?;
                check_id(ops[3], "OpGroupNonUniformShuffle* value")?;
                check_id(ops[4], "OpGroupNonUniformShuffle* lane_or_mask")?;
            }
            spirv::Op::AccessChain => {
                if ops.len() < 3 {
                    return Err(Error::InvalidInput("OpAccessChain truncated".to_owned()));
                }
                check_id(ops[0], "OpAccessChain type")?;
                register_result(ops[1], "OpAccessChain")?;
                for &id in &ops[2..] {
                    check_id(id, "OpAccessChain operand")?;
                }
                if let Some(&sc) = type_ptr_storage_classes.get(&ops[0]) {
                    ptr_storage_classes.insert(ops[1], sc);
                }
            }
            spirv::Op::Load => {
                if ops.len() < 3 || ops.len() > 4 {
                    return Err(Error::InvalidInput("OpLoad arity invalid".to_owned()));
                }
                check_id(ops[0], "OpLoad type")?;
                register_result(ops[1], "OpLoad")?;
                check_id(ops[2], "OpLoad ptr")?;
                if memory_model_kind == Some(spirv::MemoryModel::Vulkan)
                    && matches!(
                        ptr_storage_classes.get(&ops[2]).copied().flatten(),
                        Some(spirv::StorageClass::Workgroup | spirv::StorageClass::StorageBuffer)
                    )
                    && ops
                        .get(3)
                        .is_none_or(|&mask| (mask & non_private_mask) == 0)
                {
                    return Err(Error::InvalidInput(
                        "OpLoad on Workgroup/StorageBuffer under VulkanMemoryModel missing NonPrivatePointer"
                            .to_owned(),
                    ));
                }
            }
            spirv::Op::Store => {
                if ops.len() < 2 || ops.len() > 3 {
                    return Err(Error::InvalidInput("OpStore arity invalid".to_owned()));
                }
                check_id(ops[0], "OpStore ptr")?;
                check_id(ops[1], "OpStore val")?;
                if memory_model_kind == Some(spirv::MemoryModel::Vulkan)
                    && matches!(
                        ptr_storage_classes.get(&ops[0]).copied().flatten(),
                        Some(spirv::StorageClass::Workgroup | spirv::StorageClass::StorageBuffer)
                    )
                    && ops
                        .get(2)
                        .is_none_or(|&mask| (mask & non_private_mask) == 0)
                {
                    return Err(Error::InvalidInput(
                        "OpStore on Workgroup/StorageBuffer under VulkanMemoryModel missing NonPrivatePointer"
                            .to_owned(),
                    ));
                }
            }
            spirv::Op::ControlBarrier => {
                if ops.len() != 3 {
                    return Err(Error::InvalidInput("OpControlBarrier arity".to_owned()));
                }
                for &id in ops {
                    check_id(id, "OpControlBarrier")?;
                }
            }
            spirv::Op::SelectionMerge => {
                if ops.len() < 2 {
                    return Err(Error::InvalidInput("OpSelectionMerge truncated".to_owned()));
                }
                check_id(ops[0], "OpSelectionMerge target")?;
                func_branch_targets.push(ops[0]);
                seen_merge = true;
            }
            spirv::Op::LoopMerge => {
                if ops.len() < 3 {
                    return Err(Error::InvalidInput("OpLoopMerge truncated".to_owned()));
                }
                check_id(ops[0], "OpLoopMerge merge")?;
                check_id(ops[1], "OpLoopMerge continue")?;
                func_branch_targets.push(ops[0]);
                func_branch_targets.push(ops[1]);
                seen_merge = true;
            }
            spirv::Op::Branch => {
                if ops.len() != 1 {
                    return Err(Error::InvalidInput("OpBranch arity".to_owned()));
                }
                check_id(ops[0], "OpBranch target")?;
                func_branch_targets.push(ops[0]);
                in_block = false;
                seen_merge = false;
            }
            spirv::Op::BranchConditional => {
                if ops.len() < 3 {
                    return Err(Error::InvalidInput(
                        "OpBranchConditional truncated".to_owned(),
                    ));
                }
                check_id(ops[0], "OpBranchConditional cond")?;
                check_id(ops[1], "OpBranchConditional true")?;
                check_id(ops[2], "OpBranchConditional false")?;
                func_branch_targets.push(ops[1]);
                func_branch_targets.push(ops[2]);
                in_block = false;
                seen_merge = false;
            }
            spirv::Op::Return => {
                if !ops.is_empty() {
                    return Err(Error::InvalidInput(
                        "OpReturn must have no operands".to_owned(),
                    ));
                }
                in_block = false;
                seen_merge = false;
            }
            spirv::Op::Phi => {
                if ops.len() < 4 || !ops.len().is_multiple_of(2) {
                    return Err(Error::InvalidInput("OpPhi arity invalid".to_owned()));
                }
                check_id(ops[0], "OpPhi type")?;
                register_result(ops[1], "OpPhi")?;
                for pair in ops[2..].as_chunks::<2>().0 {
                    check_id(pair[0], "OpPhi value")?;
                    check_id(pair[1], "OpPhi label")?;
                    func_phi_preds.push(pair[1]);
                }
            }
            _ => {
                if ops.len() < 2 {
                    return Err(Error::InvalidInput(format!(
                        "unexpected SPIR-V instruction opcode {op_word} with {} operands",
                        ops.len()
                    )));
                }
                check_id(ops[0], "result type")?;
                register_result(ops[1], "instruction result")?;
                for &id in &ops[2..] {
                    check_id(id, "instruction operand")?;
                }
            }
        }

        offset += wc;
    }

    if in_function || in_block || function_depth == 0 || last_opcode != Some(spirv::Op::FunctionEnd)
    {
        return Err(Error::InvalidInput(
            "SPIR-V module has unbalanced function/block termination".to_owned(),
        ));
    }
    if !(has_memory_model && has_entry_point && has_exec_mode) {
        return Err(Error::InvalidInput(
            "SPIR-V module missing required MemoryModel, EntryPoint, or ExecutionMode".to_owned(),
        ));
    }
    if !capabilities.contains(&spirv::Capability::Shader) {
        return Err(Error::InvalidInput(
            "SPIR-V module missing Shader capability".to_owned(),
        ));
    }

    let has_sdot_caps = capabilities.contains(&spirv::Capability::DotProduct)
        && capabilities.contains(&spirv::Capability::DotProductInput4x8BitPacked);
    let any_sdot_cap = capabilities.contains(&spirv::Capability::DotProduct)
        || capabilities.contains(&spirv::Capability::DotProductInput4x8BitPacked);
    if has_sdot && !has_sdot_caps {
        return Err(Error::InvalidInput(
            "SPIR-V module emits OpSDot without required DotProduct capabilities".to_owned(),
        ));
    }
    if any_sdot_cap && !has_sdot_caps {
        return Err(Error::InvalidInput(
            "SPIR-V module declares incomplete DotProduct capabilities".to_owned(),
        ));
    }
    if memory_model_kind == Some(spirv::MemoryModel::Vulkan)
        && !capabilities.contains(&spirv::Capability::VulkanMemoryModel)
    {
        return Err(Error::InvalidInput(
            "SPIR-V module selects Vulkan memory model without VulkanMemoryModel capability"
                .to_owned(),
        ));
    }
    if (has_coopmat || capabilities.contains(&spirv::Capability::CooperativeMatrixKHR))
        && !(capabilities.contains(&spirv::Capability::CooperativeMatrixKHR)
            && capabilities.contains(&spirv::Capability::VulkanMemoryModel)
            && capabilities.contains(&spirv::Capability::Float16)
            && capabilities.contains(&spirv::Capability::StorageBuffer16BitAccess)
            && memory_model_kind == Some(spirv::MemoryModel::Vulkan)
            && extensions.contains("SPV_KHR_cooperative_matrix"))
    {
        return Err(Error::InvalidInput(
            "SPIR-V CooperativeMatrix module missing required capabilities, Vulkan memory model, or SPV_KHR_cooperative_matrix extension".to_owned(),
        ));
    }
    if has_group_shuffle
        && !(capabilities.contains(&spirv::Capability::GroupNonUniform)
            && capabilities.contains(&spirv::Capability::GroupNonUniformShuffle))
    {
        return Err(Error::InvalidInput(
            "SPIR-V module emits OpGroupNonUniformShuffle* without GroupNonUniformShuffle capabilities"
                .to_owned(),
        ));
    }
    match expected_sdot {
        Some(true) if !(has_sdot && has_sdot_caps) => {
            return Err(Error::InvalidInput(
                "expected OpSDot module but OpSDot or DotProduct capability is missing".to_owned(),
            ));
        }
        Some(false) if has_sdot || any_sdot_cap => {
            return Err(Error::InvalidInput(
                "portable SPIR-V module must not emit OpSDot or DotProduct capabilities".to_owned(),
            ));
        }
        _ => {}
    }

    let unique_iface: BTreeSet<u32> = entry_interface.iter().copied().collect();
    if unique_iface.len() != entry_interface.len() {
        return Err(Error::InvalidInput(
            "duplicate IDs in SPIR-V OpEntryPoint interface".to_owned(),
        ));
    }
    for var_id in &global_vars {
        if !unique_iface.contains(var_id) {
            return Err(Error::InvalidInput(format!(
                "missing global variable {var_id} from SPIR-V 1.6 OpEntryPoint interface"
            )));
        }
    }
    for var_id in &function_vars {
        if unique_iface.contains(var_id) {
            return Err(Error::InvalidInput(format!(
                "function-scoped variable {var_id} must not appear in OpEntryPoint interface"
            )));
        }
    }
    Ok(())
}

/// Extracts the declared `LocalSize` `[x, y, z]` workgroup extents from a validated SPIR-V 1.6 module.
///
/// # Errors
/// Returns `Error::InvalidInput` if the module fails structural validation or omits `LocalSize`.
pub fn extract_local_size(words: &[u32]) -> Result<[u32; 3], Error> {
    validate_spirv_module(words, None)?;
    let mut offset = 5_usize;
    while offset < words.len() {
        let header = words[offset];
        let wc = usize::try_from(header >> 16).unwrap_or(0);
        let op = spirv::Op::from_u32(header & 0xffff);
        let ops = &words[offset + 1..offset + wc];
        if op == Some(spirv::Op::ExecutionMode)
            && ops.get(1).copied().and_then(spirv::ExecutionMode::from_u32)
                == Some(spirv::ExecutionMode::LocalSize)
        {
            return Ok([ops[2], ops[3], ops[4]]);
        }
        offset += wc;
    }
    Err(Error::InvalidInput(
        "SPIR-V module missing LocalSize execution mode".to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_spirv_structure(words: &[u32], expected_sdot: Option<bool>) {
        assert_eq!(
            validate_spirv_module(words, expected_sdot),
            Ok(()),
            "SPIR-V validation failed"
        );
    }

    #[test]
    fn emitted_shaders_are_valid_spirv_and_deterministically_hashed() -> Result<(), Error> {
        let s1 = pq2_q8k_gemv(true, true);
        let s2 = pq2_q8k_gemv(true, true);
        let s3 = pq2_q8k_gemv(false, false);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);

        for (module, expected_sdot) in [
            (pq2_q8k_gemv(true, true), Some(true)),
            (pq2_q8k_gemv(true, false), Some(true)),
            (pq2_q8k_gemv(false, true), Some(false)),
            (pq2_q8k_gemv(false, false), Some(false)),
            (pq2_q8k_gemv_coalesced(true, true, false), Some(true)),
            (pq2_q8k_gemv_coalesced(true, false, true), Some(true)),
            (pq2_q8k_gemv_coalesced(false, true, false), Some(false)),
            (pq2_q8k_gemv_coalesced(false, false, true), Some(false)),
            (pq2_q8k_gemm_4tok_coalesced(true, true, false), Some(true)),
            (pq2_q8k_gemm_4tok_coalesced(true, false, true), Some(true)),
            (
                pq2_q8k_gemm_4tok_coalesced(false, false, false),
                Some(false),
            ),
            (pq2_q8k_gemm_16tok_coalesced(true, true, false), Some(true)),
            (pq2_q8k_gemm_16tok_coalesced(true, false, true), Some(true)),
            (
                pq2_q8k_gemm_16tok_coalesced(false, true, false),
                Some(false),
            ),
            (
                pq2_q8k_gemm_16tok_coalesced(false, false, true),
                Some(false),
            ),
            (pq2_q8_0_gemv(true), Some(true)),
            (pq2_q8_0_gemv(false), Some(false)),
            (pq2_q8_0_gemv_coalesced(true), Some(true)),
            (pq2_q8_0_gemv_coalesced(false), Some(false)),
            (pq2_q8_0_gemm_4tok_coalesced(true), Some(true)),
            (pq2_q8_0_gemm_4tok_coalesced(false), Some(false)),
            (ptq1_q8_0_gemv(true, true), Some(true)),
            (ptq1_q8_0_gemv(true, false), Some(true)),
            (ptq1_q8_0_gemv(false, true), Some(false)),
            (ptq1_q8_0_gemv(false, false), Some(false)),
            (ptq1_q8_0_gemv_coalesced(true, true), Some(true)),
            (ptq1_q8_0_gemv_coalesced(false, false), Some(false)),
            (ptq1_q8_0_gemm_4tok_coalesced(true, true), Some(true)),
            (ptq1_q8_0_gemm_4tok_coalesced(true, false), Some(true)),
            (ptq1_q8_0_gemm_4tok_coalesced(false, true), Some(false)),
            (ptq1_q8_0_gemm_4tok_coalesced(false, false), Some(false)),
            (ptq1_q8_0_gemm_16tok_coalesced(true, true), Some(true)),
            (ptq1_q8_0_gemm_16tok_coalesced(true, false), Some(true)),
            (ptq1_q8_0_gemm_16tok_coalesced(false, true), Some(false)),
            (ptq1_q8_0_gemm_16tok_coalesced(false, false), Some(false)),
            (ptq1_q8k_gemv(true), Some(true)),
            (ptq1_q8k_gemv(false), Some(false)),
            (ptq1_q8k_gemv_coalesced(true), Some(true)),
            (ptq1_q8k_gemv_coalesced(false), Some(false)),
            (q8_0_q8_0_gemv_coalesced(true), Some(true)),
            (q8_0_q8_0_gemv_coalesced(false), Some(false)),
            (q8_0_q8_0_gemm_4tok_coalesced(true), Some(true)),
            (q8_0_q8_0_gemm_4tok_coalesced(false), Some(false)),
            (q8_0_q8_0_gemm_16tok_coalesced(true), Some(true)),
            (q8_0_q8_0_gemm_16tok_coalesced(false), Some(false)),
        ] {
            assert_valid_spirv_structure(&module, expected_sdot);
            assert_eq!(shader_digest(&module)?.len(), 64);
        }
        assert_eq!(
            shader_digest(&q8_0_q8_0_gemv_coalesced(true))?,
            shader_digest(&q8_0_q8_0_gemv_coalesced(true))?
        );
        assert_ne!(
            shader_digest(&q8_0_q8_0_gemv_coalesced(true))?,
            shader_digest(&q8_0_q8_0_gemv_coalesced(false))?
        );
        assert_ne!(
            shader_digest(&q8_0_q8_0_gemm_4tok_coalesced(true))?,
            shader_digest(&q8_0_q8_0_gemm_4tok_coalesced(false))?
        );

        // Validator rejects tampered magic, bad version, out-of-bounds IDs, and sdot mismatch.
        assert!(validate_spirv_module(&s3, Some(true)).is_err());
        assert!(validate_spirv_module(&s1, Some(false)).is_err());
        let mut bad_magic = s3.clone();
        bad_magic[0] = 0;
        assert!(validate_spirv_module(&bad_magic, None).is_err());
        let mut bad_bound = s3;
        bad_bound[3] = 2;
        assert!(validate_spirv_module(&bad_bound, None).is_err());
        Ok(())
    }

    #[test]
    fn emitted_local_sizes_match_workgroup_contracts() -> Result<(), Error> {
        assert_eq!(extract_local_size(&pq2_q8k_gemv(true, true))?, [64, 1, 1]);
        assert_eq!(
            extract_local_size(&fused_basis_hadamard1024_q8k_4plane(true))?,
            [256, 1, 1]
        );
        assert_eq!(
            extract_local_size(&fused_basis_hadamard1024_q8_0(true, true))?,
            [256, 1, 1]
        );
        assert_eq!(
            extract_local_size(&pq2_q8k_gemm_16tok_coalesced(true, true, false))?,
            [64, 8, 1]
        );
        assert_eq!(
            extract_local_size(&q8_0_q8_0_gemm_16tok_coalesced(false))?,
            [64, 8, 1]
        );
        assert_eq!(
            extract_local_size(&ptq1_q8_0_gemm_16tok_coalesced(true, false))?,
            [64, 8, 1]
        );
        assert_eq!(
            extract_local_size(&attn_fused_gqa_prefill_f16kv())?,
            [64, 1, 1]
        );
        Ok(())
    }

    #[test]
    fn emitted_layer_and_batched_shaders_are_valid_spirv() -> Result<(), Error> {
        for module in [
            quantize_f32_to_q8k_4plane(true),
            quantize_f32_to_q8k_4plane(false),
            quantize_f32_to_q8k_4plane_batched(true),
            quantize_f32_to_q8k_4plane_batched(false),
            quantize_f32_to_q8_0(false, false),
            quantize_f32_to_q8_0(true, false),
            quantize_f32_to_q8_0(true, true),
            quantize_f32_to_q8_0_batched(false, false),
            quantize_f32_to_q8_0_batched(true, false),
            quantize_f32_to_q8_0_batched(true, true),
            fused_basis_hadamard1024_q8k_4plane(false),
            fused_basis_hadamard1024_q8k_4plane(true),
            fused_basis_hadamard1024_q8_0(false, false),
            fused_basis_hadamard1024_q8_0(true, false),
            fused_basis_hadamard1024_q8_0(true, true),
            ffn_swiglu_f32(false),
            ffn_swiglu_f32(true),
            ffn_hadamard_f32(),
            ffn_hadamard_batched_f32(),
            dot_f32_scalar(),
            attn_qk_scores(),
            attn_qk_scores_f16kv(),
            attn_softmax_f16(),
            attn_pv_accum(),
            attn_pv_accum_f16kv(),
            attn_fused_f16prob(),
            attn_fused_f16prob_f16kv(),
            attn_fused_gqa_prefill_f16kv(),
            rms_norm_f32(),
            rms_norm_batched_f32(),
            add_rms_norm_f32(),
            add_rms_norm_batched_f32(),
            residual_add_f32(),
            residual_add_batched_f32(),
            rope_f32(),
            rope_batched_f32(),
            mul_sigmoid_f32(),
            conv1d_silu_f32(),
            conv1d_silu_offset_f32(),
            conv1d_silu_batched_inplace_f32(),
            l2_norm_f32(),
            l2_norm_batched_strided_f32(),
            gdn_step_f32(),
            gdn_step_batched_token_f32(),
            gdn_scan_batched_f32(),
            gdn_gates_f32(),
            gdn_gates_batched_f32(),
            deinterleave_q_gate_f32(),
            deinterleave_q_gate_batched_f32(),
            round_f16_f32(),
            kv_append_f32(),
            kv_append_batched_f32(),
            kv_append_f16(),
            kv_append_batched_f16(),
            kv_unpack_f16_to_f32(),
            f32_matvec(),
            f32_gemm_batched(),
            lora_b_accum_f32(),
            lora_b_accum_batched_f32(),
            mul_f32_elemwise(),
            mul_f32_elemwise_batched(),
            permute_ssm_heads_f32(),
            permute_ssm_heads_batched_f32(),
            copy_slice_f32(),
            copy_slice_offset_f32(),
        ] {
            assert_valid_spirv_structure(&module, Some(false));
            assert_eq!(shader_digest(&module)?.len(), 64);
        }
        Ok(())
    }

    #[test]
    fn attn_fused_gqa_prefill_f16kv_structural_contract() -> Result<(), Error> {
        let gqa6 = attn_fused_gqa_prefill_f16kv();
        let per_head = attn_fused_f16prob_f16kv();
        assert_valid_spirv_structure(&gqa6, Some(false));
        assert_eq!(extract_local_size(&gqa6)?, [64, 1, 1]);
        assert_eq!(ATTN_FUSED_GQA6_SHARED_MEMORY_BYTES, 13_824);
        let d1 = shader_digest(&gqa6)?;
        let d2 = shader_digest(&attn_fused_gqa_prefill_f16kv())?;
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), 64);
        assert_ne!(d1, shader_digest(&per_head)?);

        // Count OpControlBarrier across the module body: 1 (QK) + 8 (max) + 8 (sum) + 1 (round) = 18.
        let mut barrier_count = 0_usize;
        let mut offset = 5_usize;
        while offset < gqa6.len() {
            let header = gqa6[offset];
            let wc = usize::try_from(header >> 16).unwrap_or(0);
            if spirv::Op::from_u32(header & 0xFFFF) == Some(spirv::Op::ControlBarrier) {
                barrier_count += 1;
            }
            offset += wc;
        }
        assert_eq!(barrier_count, 18);
        Ok(())
    }

    #[test]
    fn wave64_subgroup_shuffle_shaders_are_valid_spirv_and_cut_barriers() -> Result<(), Error> {
        let count_barriers = |words: &[u32]| -> usize {
            let mut barriers = 0_usize;
            let mut offset = 5_usize;
            while offset < words.len() {
                let header = words[offset];
                let wc = usize::try_from(header >> 16).unwrap_or(0);
                if spirv::Op::from_u32(header & 0xFFFF) == Some(spirv::Op::ControlBarrier) {
                    barriers += 1;
                }
                offset += wc;
            }
            barriers
        };

        for module in [
            quantize_f32_to_q8k_4plane_with_subgroup(true, true),
            quantize_f32_to_q8k_4plane_with_subgroup(false, true),
            fused_basis_hadamard1024_q8k_4plane_with_subgroup(true, true),
            fused_basis_hadamard1024_q8k_4plane_with_subgroup(false, true),
            fused_basis_hadamard1024_q8_0_with_subgroup(false, false, true),
            fused_basis_hadamard1024_q8_0_with_subgroup(true, false, true),
            fused_basis_hadamard1024_q8_0_with_subgroup(true, true, true),
            attn_softmax_f16_with_subgroup(true),
            attn_fused_f16prob_with_subgroup(true),
            attn_fused_f16prob_f16kv_with_subgroup(true),
            attn_fused_gqa_prefill_f16kv_with_subgroup(true),
            rms_norm_f32_with_subgroup(true),
            add_rms_norm_f32_with_subgroup(true),
            l2_norm_f32_with_subgroup(true),
            l2_norm_batched_strided_f32_with_subgroup(true),
            gdn_step_f32_with_subgroup(true),
            gdn_step_batched_token_f32_with_subgroup(true),
            gdn_scan_batched_f32_with_subgroup(true),
            f32_matvec_with_subgroup(true),
            f32_gemm_batched_with_subgroup(true),
            vocab_argmax_stage1_with_subgroup(false),
            vocab_argmax_stage1_with_subgroup(true),
            vocab_argmax_stage2_with_subgroup(false),
            vocab_argmax_stage2_with_subgroup(true),
        ] {
            assert_valid_spirv_structure(&module, Some(false));
            assert_eq!(shader_digest(&module)?.len(), 64);
        }

        assert_eq!(
            count_barriers(&quantize_f32_to_q8k_4plane_with_subgroup(true, true)),
            0
        );
        assert_eq!(count_barriers(&attn_softmax_f16_with_subgroup(true)), 0);
        assert_eq!(count_barriers(&rms_norm_f32_with_subgroup(true)), 0);
        assert_eq!(count_barriers(&l2_norm_f32_with_subgroup(true)), 0);
        assert_eq!(count_barriers(&gdn_step_f32_with_subgroup(true)), 0);
        assert_eq!(count_barriers(&gdn_scan_batched_f32_with_subgroup(true)), 0);
        assert_eq!(count_barriers(&f32_matvec_with_subgroup(true)), 0);
        assert_eq!(count_barriers(&f32_gemm_batched_with_subgroup(true)), 0);
        assert_eq!(
            count_barriers(&attn_fused_gqa_prefill_f16kv_with_subgroup(true)),
            2
        );
        assert_eq!(
            count_barriers(&fused_basis_hadamard1024_q8k_4plane_with_subgroup(
                true, true
            )),
            2
        );
        assert_eq!(
            count_barriers(&fused_basis_hadamard1024_q8_0_with_subgroup(
                true, true, true
            )),
            2
        );
        Ok(())
    }

    #[test]
    fn gemm32_splitk_and_f16_lora_shaders_are_valid_spirv() -> Result<(), Error> {
        for (module, expected_sdot) in [
            (pq2_q8k_gemm_32tok_coalesced(true, true, false), Some(true)),
            (
                pq2_q8k_gemm_32tok_coalesced(false, false, true),
                Some(false),
            ),
            (pq2_q8_0_gemm_32tok_coalesced(true), Some(true)),
            (pq2_q8_0_gemm_32tok_coalesced(false), Some(false)),
            (q8_0_q8_0_gemm_32tok_coalesced(true), Some(true)),
            (q8_0_q8_0_gemm_32tok_coalesced(false), Some(false)),
            (ptq1_q8_0_gemm_32tok_coalesced(true, true), Some(true)),
            (ptq1_q8_0_gemm_32tok_coalesced(false, false), Some(false)),
            (pq2_q8k_gemv_splitk(true, true, false), Some(true)),
            (pq2_q8k_gemv_splitk(false, false, true), Some(false)),
            (pq2_q8_0_gemv_splitk(true), Some(true)),
            (pq2_q8_0_gemv_splitk(false), Some(false)),
            (q8_0_q8_0_gemv_splitk(true), Some(true)),
            (q8_0_q8_0_gemv_splitk(false), Some(false)),
            (ptq1_q8_0_gemv_splitk(true, true), Some(true)),
            (ptq1_q8_0_gemv_splitk(false, false), Some(false)),
            (f16_matvec_with_subgroup(false), Some(false)),
            (f16_matvec_with_subgroup(true), Some(false)),
            (f16_gemm_batched_with_subgroup(false), Some(false)),
            (f16_gemm_batched_with_subgroup(true), Some(false)),
            (lora_b_accum_f16(), Some(false)),
            (lora_b_accum_batched_f16(), Some(false)),
        ] {
            assert_valid_spirv_structure(&module, expected_sdot);
            assert_eq!(shader_digest(&module)?.len(), 64);
        }
        assert_eq!(
            extract_local_size(&pq2_q8k_gemm_32tok_coalesced(true, true, false))?,
            [64, 8, 1]
        );
        assert_eq!(
            extract_local_size(&pq2_q8k_gemv_splitk(true, true, false))?,
            [64, 4, 1]
        );
        let count_barriers = |words: &[u32]| -> usize {
            let mut barriers = 0_usize;
            let mut offset = 5_usize;
            while offset < words.len() {
                let header = words[offset];
                let wc = usize::try_from(header >> 16).unwrap_or(0);
                if spirv::Op::from_u32(header & 0xFFFF) == Some(spirv::Op::ControlBarrier) {
                    barriers += 1;
                }
                offset += wc;
            }
            barriers
        };
        assert_eq!(count_barriers(&f16_matvec_with_subgroup(true)), 0);
        assert_eq!(count_barriers(&f16_gemm_batched_with_subgroup(true)), 0);
        Ok(())
    }

    #[test]
    fn flash_gqa6_tap_major_conv1d_and_vec4_gdn_shaders_are_valid_spirv() -> Result<(), Error> {
        let count_barriers = |words: &[u32]| -> usize {
            let mut barriers = 0_usize;
            let mut offset = 5_usize;
            while offset < words.len() {
                let header = words[offset];
                let wc = usize::try_from(header >> 16).unwrap_or(0);
                if spirv::Op::from_u32(header & 0xFFFF) == Some(spirv::Op::ControlBarrier) {
                    barriers += 1;
                }
                offset += wc;
            }
            barriers
        };
        for module in [
            attn_flash_gqa6_prefill_f16kv_with_subgroup(false),
            attn_flash_gqa6_prefill_f16kv_with_subgroup(true),
            attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup(false),
            attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup(true),
            attn_flash_gqa6_decode_splitk_f16kv_with_subgroup(false),
            attn_flash_gqa6_decode_splitk_f16kv_with_subgroup(true),
            attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(false),
            attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(true),
            attn_flash_decode_combine_f32(),
            attn_flash_decode_combine_with_params_f32(),
            conv1d_silu_tap_major_f32(),
            conv1d_silu_offset_tap_major_f32(),
            conv1d_silu_batched_inplace_tap_major_f32(),
            conv1d_silu_batched_inplace_tap_major_k4_f32(),
            gdn_step_2row_vec4_f32_with_subgroup(false),
            gdn_step_2row_vec4_f32_with_subgroup(true),
            gdn_scan_batched_2row_vec4_f32_with_subgroup(false),
            gdn_scan_batched_2row_vec4_f32_with_subgroup(true),
        ] {
            assert_valid_spirv_structure(&module, Some(false));
            assert_eq!(shader_digest(&module)?.len(), 64);
        }
        assert_eq!(
            extract_local_size(&attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup(true))?,
            [64, 4, 1]
        );
        assert_eq!(
            count_barriers(&gdn_step_2row_vec4_f32_with_subgroup(true)),
            0
        );
        assert_eq!(
            count_barriers(&gdn_scan_batched_2row_vec4_f32_with_subgroup(true)),
            0
        );
        assert_eq!(
            count_barriers(&attn_flash_gqa6_prefill_f16kv_with_subgroup(true)),
            2
        );
        assert_eq!(
            count_barriers(&attn_flash_gqa6_prefill_bq4_f16kv_with_subgroup(true)),
            4
        );
        assert_eq!(
            count_barriers(&attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(
                true
            )),
            0
        );
        assert_eq!(count_barriers(&attn_flash_decode_combine_f32()), 1);
        assert_eq!(
            count_barriers(&attn_flash_decode_combine_with_params_f32()),
            1
        );
        Ok(())
    }

    fn count_spirv_barriers(words: &[u32]) -> usize {
        let mut barriers = 0_usize;
        let mut offset = 5_usize;
        while offset < words.len() {
            let header = words[offset];
            let wc = usize::try_from(header >> 16).unwrap_or(0);
            if spirv::Op::from_u32(header & 0xFFFF) == Some(spirv::Op::ControlBarrier) {
                barriers += 1;
            }
            offset += wc;
        }
        barriers
    }

    #[test]
    fn fused_layer_kernels_are_valid_spirv_and_match_barrier_contracts() -> Result<(), Error> {
        for module in [
            gated_rms_norm_f32(false),
            gated_rms_norm_f32(true),
            gated_rms_norm_f32_with_subgroup(false, true),
            gated_rms_norm_f32_with_subgroup(true, true),
            rms_norm_rope_kv_append_f16(),
            rms_norm_rope_kv_append_f16_with_subgroup(true),
            deinterleave_q_gate_rms_norm_rope(),
            deinterleave_q_gate_rms_norm_rope_with_subgroup(true),
            swiglu_hadamard1024_q8k_4plane(false),
            swiglu_hadamard1024_q8k_4plane(true),
            swiglu_hadamard1024_q8k_4plane_with_subgroup(false, true),
            swiglu_hadamard1024_q8k_4plane_with_subgroup(true, true),
            swiglu_hadamard1024_q8_0(false, false),
            swiglu_hadamard1024_q8_0(true, false),
            swiglu_hadamard1024_q8_0(true, true),
            swiglu_hadamard1024_q8_0_with_subgroup(false, false, true),
            swiglu_hadamard1024_q8_0_with_subgroup(true, false, true),
            swiglu_hadamard1024_q8_0_with_subgroup(true, true, true),
        ] {
            assert_valid_spirv_structure(&module, Some(false));
            assert_eq!(shader_digest(&module)?.len(), 64);
        }

        assert_eq!(extract_local_size(&gated_rms_norm_f32(true))?, [64, 1, 1]);
        assert_eq!(
            extract_local_size(&rms_norm_rope_kv_append_f16())?,
            [64, 1, 1]
        );
        assert_eq!(
            extract_local_size(&deinterleave_q_gate_rms_norm_rope())?,
            [64, 1, 1]
        );
        assert_eq!(
            extract_local_size(&swiglu_hadamard1024_q8k_4plane(true))?,
            [256, 1, 1]
        );

        assert_eq!(
            count_spirv_barriers(&gated_rms_norm_f32_with_subgroup(true, true)),
            0
        );
        assert_eq!(
            count_spirv_barriers(&rms_norm_rope_kv_append_f16_with_subgroup(true)),
            2
        );
        assert_eq!(
            count_spirv_barriers(&deinterleave_q_gate_rms_norm_rope_with_subgroup(true)),
            1
        );
        assert_eq!(
            count_spirv_barriers(&swiglu_hadamard1024_q8k_4plane_with_subgroup(true, true)),
            2
        );

        assert_ne!(
            shader_digest(&gated_rms_norm_f32(true))?,
            shader_digest(&gated_rms_norm_f32(false))?
        );
        assert_ne!(
            shader_digest(&swiglu_hadamard1024_q8k_4plane(true))?,
            shader_digest(&swiglu_hadamard1024_q8k_4plane(false))?
        );
        assert_ne!(
            shader_digest(&rms_norm_rope_kv_append_f16_with_subgroup(true))?,
            shader_digest(&rms_norm_rope_kv_append_f16_with_subgroup(false))?
        );
        assert_ne!(
            shader_digest(&deinterleave_q_gate_rms_norm_rope_with_subgroup(true))?,
            shader_digest(&deinterleave_q_gate_rms_norm_rope_with_subgroup(false))?
        );
        Ok(())
    }

    #[test]
    fn vec4_and_4row_gdn_kernels_are_valid_spirv_and_match_barrier_contracts() -> Result<(), Error>
    {
        for module in [
            rms_norm_vec4_f32(),
            rms_norm_vec4_f32_with_subgroup(true),
            add_rms_norm_vec4_f32(),
            add_rms_norm_vec4_f32_with_subgroup(true),
            gdn_step_4row_d128_vec4_f32_with_subgroup(false),
            gdn_step_4row_d128_vec4_f32_with_subgroup(true),
            gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(false),
            gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(true),
            f32_matvec_vec4(),
            f32_matvec_vec4_with_subgroup(true),
            f32_gemm_batched_vec4(),
            f32_gemm_batched_vec4_with_subgroup(true),
        ] {
            assert_valid_spirv_structure(&module, Some(false));
            assert_eq!(shader_digest(&module)?.len(), 64);
        }

        assert_eq!(
            extract_local_size(&rms_norm_vec4_f32_with_subgroup(true))?,
            [256, 1, 1]
        );
        assert_eq!(
            extract_local_size(&add_rms_norm_vec4_f32_with_subgroup(true))?,
            [256, 1, 1]
        );
        assert_eq!(
            extract_local_size(&gdn_step_4row_d128_vec4_f32_with_subgroup(true))?,
            [32, 4, 1]
        );
        assert_eq!(
            extract_local_size(&gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(true))?,
            [32, 4, 1]
        );
        assert_eq!(
            extract_local_size(&f32_matvec_vec4_with_subgroup(true))?,
            [64, 1, 1]
        );
        assert_eq!(
            extract_local_size(&f32_gemm_batched_vec4_with_subgroup(true))?,
            [64, 1, 1]
        );

        assert_eq!(
            count_spirv_barriers(&rms_norm_vec4_f32_with_subgroup(true)),
            1
        );
        assert_eq!(
            count_spirv_barriers(&add_rms_norm_vec4_f32_with_subgroup(true)),
            1
        );
        assert_eq!(
            count_spirv_barriers(&gdn_step_4row_d128_vec4_f32_with_subgroup(true)),
            0
        );
        assert_eq!(
            count_spirv_barriers(&gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(true)),
            2
        );
        assert_eq!(
            count_spirv_barriers(&f32_matvec_vec4_with_subgroup(true)),
            0
        );
        assert_eq!(
            count_spirv_barriers(&f32_gemm_batched_vec4_with_subgroup(true)),
            0
        );
        Ok(())
    }

    #[test]
    fn fused_conv1d_gdn_gates_preserves_gate_arithmetic_spirv() -> Result<(), Error> {
        let separate_gates = gdn_gates_batched_f32();
        for use_subgroup in [false, true] {
            let conv = conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(
                use_subgroup,
            );
            let fused = conv1d_silu_l2_norm_gdn_gates_k4_d128_f32(use_subgroup);
            assert_valid_spirv_structure(&fused, Some(false));
            assert_eq!(extract_local_size(&fused)?, [64, 1, 1]);
            assert_eq!(count_spirv_barriers(&fused), count_spirv_barriers(&conv));
            for op in [
                spirv::Op::FAdd,
                spirv::Op::FSub,
                spirv::Op::FMul,
                spirv::Op::FDiv,
                spirv::Op::ExtInst,
            ] {
                assert_eq!(
                    count_opcode(&fused, op),
                    count_opcode(&conv, op) + count_opcode(&separate_gates, op),
                    "{op:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn f32_32tok_vec4_and_fused_conv1d_l2_norm_kernels_are_valid_spirv() -> Result<(), Error> {
        let gemm32_lds = f32_gemm_32tok_vec4();
        let gemm32_sub = f32_gemm_32tok_vec4_with_subgroup(true);
        let conv_l2_lds = conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32();
        let conv_l2_sub =
            conv1d_silu_l2_norm_batched_inplace_tap_major_k4_d128_f32_with_subgroup(true);

        for module in [&gemm32_lds, &gemm32_sub, &conv_l2_lds, &conv_l2_sub] {
            assert_valid_spirv_structure(module, Some(false));
            assert_eq!(shader_digest(module)?.len(), 64);
        }

        assert_eq!(extract_local_size(&gemm32_lds)?, [64, 8, 1]);
        assert_eq!(extract_local_size(&gemm32_sub)?, [64, 8, 1]);
        assert_eq!(extract_local_size(&conv_l2_lds)?, [64, 1, 1]);
        assert_eq!(extract_local_size(&conv_l2_sub)?, [64, 1, 1]);

        assert_eq!(workgroup_vec4_array_len(&gemm32_lds), Some(128));
        assert_eq!(workgroup_vec4_array_len(&gemm32_sub), Some(128));
        assert_ne!(shader_digest(&gemm32_lds)?, shader_digest(&gemm32_sub)?);
        assert_ne!(shader_digest(&conv_l2_lds)?, shader_digest(&conv_l2_sub)?);
        assert_eq!(count_spirv_barriers(&conv_l2_sub), 0);
        assert!(count_spirv_barriers(&conv_l2_lds) > 0);
        Ok(())
    }

    fn verify_add_rms_norm_loads_before_residual_store(words: &[u32]) {
        use std::collections::{HashMap, HashSet};
        let mut storage_vars = Vec::new();
        let mut bindings: HashMap<u32, u32> = HashMap::new();
        let mut ptr_origin: HashMap<u32, u32> = HashMap::new();
        let mut res_loads = 0_usize;
        let mut delta_loads = 0_usize;
        let mut res_stores = 0_usize;
        let mut saw_res_store = false;

        let mut offset = 5_usize;
        while offset < words.len() {
            let header = words[offset];
            let wc = usize::try_from(header >> 16).unwrap_or(0);
            let op = spirv::Op::from_u32(header & 0xFFFF);
            let ops = &words[offset + 1..offset + wc];
            match op {
                Some(spirv::Op::Decorate)
                    if ops.len() >= 3 && ops[1] == spirv::Decoration::Binding.word() =>
                {
                    bindings.insert(ops[0], ops[2]);
                }
                Some(spirv::Op::Variable)
                    if ops.len() >= 3 && ops[2] == spirv::StorageClass::StorageBuffer.word() =>
                {
                    storage_vars.push(ops[1]);
                }
                Some(spirv::Op::AccessChain) if ops.len() >= 3 => {
                    if let Some(&binding) = bindings.get(&ops[2]) {
                        ptr_origin.insert(ops[1], binding);
                    }
                }
                Some(spirv::Op::Load) if ops.len() >= 3 => {
                    if let Some(&binding) = ptr_origin.get(&ops[2])
                        && (binding == 0 || binding == 1)
                    {
                        assert!(
                            !saw_res_store,
                            "binding {binding} loaded after first residual store"
                        );
                        if binding == 0 {
                            res_loads += 1;
                        } else {
                            delta_loads += 1;
                        }
                    }
                }
                Some(spirv::Op::Store) if ops.len() >= 2 => {
                    if let Some(&binding) = ptr_origin.get(&ops[0])
                        && binding == 0
                    {
                        saw_res_store = true;
                        res_stores += 1;
                    }
                }
                _ => {}
            }
            offset += wc;
        }
        assert_eq!(storage_vars.len(), 4);
        let unique: HashSet<u32> = storage_vars.into_iter().collect();
        assert_eq!(unique.len(), 4);
        assert_eq!(res_loads, MAX_RMS_NORM_VEC4_CHUNKS);
        assert_eq!(delta_loads, MAX_RMS_NORM_VEC4_CHUNKS);
        assert_eq!(res_stores, MAX_RMS_NORM_VEC4_CHUNKS);
    }

    fn workgroup_vec4_array_len(words: &[u32]) -> Option<u32> {
        use std::collections::HashMap;
        let mut consts: HashMap<u32, u32> = HashMap::new();
        let mut vec4_t = None;
        let mut offset = 5_usize;
        while offset < words.len() {
            let header = words[offset];
            let wc = usize::try_from(header >> 16).unwrap_or(0);
            let op = spirv::Op::from_u32(header & 0xFFFF);
            let ops = &words[offset + 1..offset + wc];
            match op {
                Some(spirv::Op::TypeFloat) if ops.len() >= 2 && ops[1] == 32 => {
                    // f32_t captured by OP_TYPE_VECTOR check below
                }
                Some(spirv::Op::TypeVector) if ops.len() >= 3 && ops[2] == 4 => {
                    vec4_t = Some(ops[0]);
                }
                Some(spirv::Op::Constant) if ops.len() >= 3 => {
                    consts.insert(ops[1], ops[2]);
                }
                Some(spirv::Op::TypeArray) if ops.len() >= 3 && Some(ops[1]) == vec4_t => {
                    return consts.get(&ops[2]).copied();
                }
                _ => {}
            }
            offset += wc;
        }
        None
    }

    #[test]
    fn add_rms_norm_vec4_loads_precede_residual_stores() {
        verify_add_rms_norm_loads_before_residual_store(&add_rms_norm_vec4_f32());
        verify_add_rms_norm_loads_before_residual_store(&add_rms_norm_vec4_f32_with_subgroup(true));
    }

    #[test]
    fn four_row_gdn_scan_uses_4token_staging() {
        assert_eq!(
            workgroup_vec4_array_len(&gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(false)),
            Some(256)
        );
        assert_eq!(
            workgroup_vec4_array_len(&gdn_scan_batched_4row_d128_vec4_f32_with_subgroup(true)),
            Some(256)
        );
    }

    #[test]
    fn vocab_argmax_orders_raw_float_encodings_as_integers() {
        for module in [
            vocab_argmax_stage1_with_subgroup(false),
            vocab_argmax_stage1_with_subgroup(true),
            vocab_argmax_stage2_with_subgroup(false),
            vocab_argmax_stage2_with_subgroup(true),
        ] {
            assert_eq!(count_opcode(&module, spirv::Op::FOrdEqual), 0);
            assert_eq!(count_opcode(&module, spirv::Op::FOrdGreaterThan), 0);
            assert_eq!(count_opcode(&module, spirv::Op::Bitcast), 0);
            assert!(count_opcode(&module, spirv::Op::ULessThan) > 0);
            assert!(count_opcode(&module, spirv::Op::ISub) > 0);
        }
    }

    #[test]
    fn compact_top_k_shader_uses_integer_rank_and_workgroup_barriers() -> Result<(), Error> {
        let module = vocab_top_k_tiles();
        assert_valid_spirv_structure(&module, Some(false));
        assert_eq!(extract_local_size(&module)?, [256, 1, 1]);
        assert_eq!(count_opcode(&module, spirv::Op::FOrdEqual), 0);
        assert_eq!(count_opcode(&module, spirv::Op::FOrdGreaterThan), 0);
        assert_eq!(count_opcode(&module, spirv::Op::Bitcast), 0);
        assert_eq!(count_opcode(&module, spirv::Op::ControlBarrier), 37);

        let sg_module = vocab_top_k_tiles_with_subgroup(true);
        assert_valid_spirv_structure(&sg_module, Some(false));
        assert_eq!(extract_local_size(&sg_module)?, [256, 1, 1]);
        assert_eq!(count_opcode(&sg_module, spirv::Op::FOrdEqual), 0);
        assert_eq!(count_opcode(&sg_module, spirv::Op::FOrdGreaterThan), 0);
        assert_eq!(count_opcode(&sg_module, spirv::Op::Bitcast), 0);
        assert_eq!(count_opcode(&sg_module, spirv::Op::ControlBarrier), 6);
        assert!(count_opcode(&sg_module, spirv::Op::GroupNonUniformShuffleXor) > 0);
        Ok(())
    }

    fn count_opcode(words: &[u32], target_op: spirv::Op) -> usize {
        let mut count = 0_usize;
        let mut offset = 5_usize;
        while offset < words.len() {
            let header = words[offset];
            let wc = usize::try_from(header >> 16).unwrap_or(0);
            if spirv::Op::from_u32(header & 0xFFFF) == Some(target_op) {
                count += 1;
            }
            offset += wc;
        }
        count
    }

    #[test]
    fn pq2_integer_trees_cover_all_dots_before_each_half_sum() {
        for words in [
            pq2_q8k_gemv_coalesced(true, true, false),
            pq2_q8k_gemv_splitk(true, false, false),
            pq2_q8k_gate_up_swiglu_gemv_coalesced(true, true, true),
            pq2_q8k_gate_up_swiglu_gemv_splitk(true, false, false),
            pq2_q8k_gate_up_swiglu_4tok_coalesced(true, true, true),
            pq2_q8k_gemm_4tok_coalesced(true, false, false),
            pq2_q8k_gemm_16tok_coalesced(true, true, true),
            pq2_q8k_gemm_32tok_coalesced(true, false, false),
            pq2_q8k_gemm_32tok_128x32_coalesced(true, true, true),
            pq2_q8k_verify_mcr_gemv(true, false, false, 2, 8),
        ] {
            assert_valid_spirv_structure(&words, Some(true));
            // Each dot result is consumed exactly once. Track the number of
            // leaves and longest integer addition path to each half-sum fixup.
            let mut pending = BTreeMap::<u32, (usize, usize)>::new();
            let mut offset = 5;
            let mut blocks = 0;
            while offset < words.len() {
                let header = words[offset];
                let len = usize::try_from(header >> 16).unwrap_or(0);
                let ops = &words[offset + 1..offset + len];
                match spirv::Op::from_u32(header & 0xffff) {
                    Some(spirv::Op::SDot) => {
                        pending.insert(ops[1], (1, 0));
                    }
                    Some(spirv::Op::IAdd) => {
                        let (na, da) = pending.remove(&ops[2]).unwrap_or_default();
                        let (nb, db) = pending.remove(&ops[3]).unwrap_or_default();
                        if na + nb != 0 {
                            pending.insert(ops[1], (na + nb, 1 + da.max(db)));
                        }
                    }
                    Some(spirv::Op::ISub) => {
                        if let Some(tree) = pending.remove(&ops[2]) {
                            assert_eq!(tree, (32, 10));
                            blocks += 1;
                        }
                    }
                    _ => {}
                }
                offset += len;
            }
            assert!(pending.is_empty());
            assert!(blocks > 0);
            assert_eq!(blocks * 32, count_opcode(&words, spirv::Op::SDot));
        }
    }

    #[test]
    fn decode_pq2_gemvs_and_4tok_swiglu_are_valid_spirv() -> Result<(), Error> {
        for use_sdot in [false, true] {
            for &fused in &[false, true] {
                for &has_residual in &[false, true] {
                    for module in [
                        pq2_q8k_gemv_coalesced(use_sdot, fused, has_residual),
                        pq2_q8k_gemv_splitk(use_sdot, fused, has_residual),
                    ] {
                        assert_valid_spirv_structure(&module, Some(use_sdot));
                        assert_eq!(shader_digest(&module)?.len(), 64);
                    }
                }
                for &pinned_swiglu in &[false, true] {
                    for module in [
                        pq2_q8k_gate_up_swiglu_gemv_coalesced(use_sdot, fused, pinned_swiglu),
                        pq2_q8k_gate_up_swiglu_4tok_coalesced(use_sdot, fused, pinned_swiglu),
                    ] {
                        assert_valid_spirv_structure(&module, Some(use_sdot));
                        assert_eq!(shader_digest(&module)?.len(), 64);
                    }
                }
            }

            for module in [
                pq2_q8_0_gemv_coalesced(use_sdot),
                pq2_q8_0_gemv_splitk(use_sdot),
            ] {
                assert_valid_spirv_structure(&module, Some(use_sdot));
                assert_eq!(shader_digest(&module)?.len(), 64);
            }

            for &pinned_swiglu in &[false, true] {
                for module in [
                    pq2_q8_0_gate_up_swiglu_gemv_coalesced(use_sdot, pinned_swiglu),
                    pq2_q8_0_gate_up_swiglu_4tok_coalesced(use_sdot, pinned_swiglu),
                ] {
                    assert_valid_spirv_structure(&module, Some(use_sdot));
                    assert_eq!(shader_digest(&module)?.len(), 64);
                }
            }
        }
        assert!(
            count_opcode(
                &pq2_q8k_gate_up_swiglu_4tok_coalesced(true, true, true),
                spirv::Op::TypeVector,
            ) >= 1
        );
        Ok(())
    }

    #[test]
    fn decode_ptq1_gemvs_and_4tok_swiglu_are_valid_spirv() -> Result<(), Error> {
        for use_sdot in [false, true] {
            for &pinned_4lane in &[false, true] {
                for module in [
                    ptq1_q8_0_gemv_coalesced(use_sdot, pinned_4lane),
                    ptq1_q8_0_gemv_splitk(use_sdot, pinned_4lane),
                ] {
                    assert_valid_spirv_structure(&module, Some(use_sdot));
                    assert_eq!(shader_digest(&module)?.len(), 64);
                }
                for &pinned_swiglu in &[false, true] {
                    for module in [
                        ptq1_q8_0_gate_up_swiglu_gemv_coalesced(
                            use_sdot,
                            pinned_4lane,
                            pinned_swiglu,
                        ),
                        ptq1_q8_0_gate_up_swiglu_4tok_coalesced(
                            use_sdot,
                            pinned_4lane,
                            pinned_swiglu,
                        ),
                    ] {
                        assert_valid_spirv_structure(&module, Some(use_sdot));
                        assert_eq!(shader_digest(&module)?.len(), 64);
                    }
                }
            }
        }
        assert!(
            count_opcode(
                &ptq1_q8_0_gate_up_swiglu_4tok_coalesced(true, true, true),
                spirv::Op::TypeVector,
            ) >= 1
        );
        Ok(())
    }

    #[test]
    fn add_rms_norm_hadamard1024_uses_subgroup_shuffle_when_enabled() -> Result<(), Error> {
        for &pinned in &[false, true] {
            let q8k_no_sub = add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(pinned, false);
            let q8k_sub = add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(pinned, true);
            assert_valid_spirv_structure(&q8k_no_sub, Some(false));
            assert_valid_spirv_structure(&q8k_sub, Some(false));
            assert_ne!(shader_digest(&q8k_no_sub)?, shader_digest(&q8k_sub)?);
            assert_eq!(
                count_opcode(&q8k_no_sub, spirv::Op::GroupNonUniformShuffleXor),
                0
            );
            assert!(count_opcode(&q8k_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
            assert!(count_spirv_barriers(&q8k_sub) < count_spirv_barriers(&q8k_no_sub));

            for &native_scale in &[false, true] {
                let q8_0_no_sub =
                    add_rms_norm_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false);
                let q8_0_sub =
                    add_rms_norm_hadamard1024_q8_0_with_subgroup(pinned, native_scale, true);
                assert_valid_spirv_structure(&q8_0_no_sub, Some(false));
                assert_valid_spirv_structure(&q8_0_sub, Some(false));
                assert_ne!(shader_digest(&q8_0_no_sub)?, shader_digest(&q8_0_sub)?);
                assert_eq!(
                    count_opcode(&q8_0_no_sub, spirv::Op::GroupNonUniformShuffleXor),
                    0
                );
                assert!(count_opcode(&q8_0_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
                assert!(count_spirv_barriers(&q8_0_sub) < count_spirv_barriers(&q8_0_no_sub));
            }
        }
        Ok(())
    }

    #[test]
    fn gated_rms_norm_and_mul_sigmoid_hadamard1024_are_valid_spirv_and_use_subgroup_shuffle()
    -> Result<(), Error> {
        for &pinned in &[false, true] {
            let gated_q8k_no_sub =
                gated_rms_norm_hadamard1024_q8k_4plane_with_subgroup(pinned, false);
            let gated_q8k_sub = gated_rms_norm_hadamard1024_q8k_4plane_with_subgroup(pinned, true);
            let ms_q8k_no_sub = mul_sigmoid_hadamard1024_q8k_4plane_with_subgroup(pinned, false);
            let ms_q8k_sub = mul_sigmoid_hadamard1024_q8k_4plane_with_subgroup(pinned, true);

            for module in [
                &gated_q8k_no_sub,
                &gated_q8k_sub,
                &ms_q8k_no_sub,
                &ms_q8k_sub,
            ] {
                assert_valid_spirv_structure(module, Some(false));
                assert_eq!(shader_digest(module)?.len(), 64);
                assert_eq!(extract_local_size(module)?, [256, 1, 1]);
            }

            assert_ne!(
                shader_digest(&gated_q8k_no_sub)?,
                shader_digest(&gated_q8k_sub)?
            );
            assert_ne!(shader_digest(&ms_q8k_no_sub)?, shader_digest(&ms_q8k_sub)?);
            assert_ne!(
                shader_digest(&ms_q8k_sub)?,
                shader_digest(&swiglu_hadamard1024_q8k_4plane_with_subgroup(pinned, true))?
            );
            assert_eq!(
                count_opcode(&gated_q8k_no_sub, spirv::Op::GroupNonUniformShuffleXor),
                0
            );
            assert!(count_opcode(&gated_q8k_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
            assert!(count_spirv_barriers(&gated_q8k_sub) < count_spirv_barriers(&gated_q8k_no_sub));
            assert_eq!(
                count_opcode(&ms_q8k_no_sub, spirv::Op::GroupNonUniformShuffleXor),
                0
            );
            assert!(count_opcode(&ms_q8k_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
            assert!(count_spirv_barriers(&ms_q8k_sub) < count_spirv_barriers(&ms_q8k_no_sub));
            assert_eq!(count_spirv_barriers(&ms_q8k_sub), 2);

            for &native_scale in &[false, true] {
                let g_q8_no_sub =
                    gated_rms_norm_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false);
                let g_q8_sub =
                    gated_rms_norm_hadamard1024_q8_0_with_subgroup(pinned, native_scale, true);
                let m_q8_no_sub =
                    mul_sigmoid_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false);
                let m_q8_sub =
                    mul_sigmoid_hadamard1024_q8_0_with_subgroup(pinned, native_scale, true);

                for module in [&g_q8_no_sub, &g_q8_sub, &m_q8_no_sub, &m_q8_sub] {
                    assert_valid_spirv_structure(module, Some(false));
                    assert_eq!(shader_digest(module)?.len(), 64);
                    assert_eq!(extract_local_size(module)?, [256, 1, 1]);
                }

                assert_ne!(shader_digest(&g_q8_no_sub)?, shader_digest(&g_q8_sub)?);
                assert_ne!(shader_digest(&m_q8_no_sub)?, shader_digest(&m_q8_sub)?);
                assert_eq!(
                    count_opcode(&g_q8_no_sub, spirv::Op::GroupNonUniformShuffleXor),
                    0
                );
                assert!(count_opcode(&g_q8_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
                assert!(count_spirv_barriers(&g_q8_sub) < count_spirv_barriers(&g_q8_no_sub));
                assert_eq!(
                    count_opcode(&m_q8_no_sub, spirv::Op::GroupNonUniformShuffleXor),
                    0
                );
                assert!(count_opcode(&m_q8_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
                assert!(count_spirv_barriers(&m_q8_sub) < count_spirv_barriers(&m_q8_no_sub));
            }
        }
        assert_ne!(
            shader_digest(&gated_rms_norm_hadamard1024_q8k_4plane(true))?,
            shader_digest(&gated_rms_norm_hadamard1024_q8k_4plane(false))?
        );
        assert_ne!(
            shader_digest(&mul_sigmoid_hadamard1024_q8k_4plane(true))?,
            shader_digest(&mul_sigmoid_hadamard1024_q8k_4plane(false))?
        );
        Ok(())
    }

    fn workgroup_array_lens_by_elem(words: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        use std::collections::HashMap;
        let mut consts: HashMap<u32, u32> = HashMap::new();
        let mut uint32_t = None;
        let mut float32_t = None;
        let mut uint4_t = None;
        let mut float4_t = None;
        let mut f32_lens = Vec::new();
        let mut float4_lens = Vec::new();
        let mut u32_lens = Vec::new();
        let mut uint4_lens = Vec::new();

        let mut offset = 5_usize;
        while offset < words.len() {
            let header = words[offset];
            let wc = usize::try_from(header >> 16).unwrap_or(0);
            let op = spirv::Op::from_u32(header & 0xFFFF);
            let ops = &words[offset + 1..offset + wc];
            match op {
                Some(spirv::Op::TypeInt) if ops.len() >= 3 && ops[1] == 32 && ops[2] == 0 => {
                    uint32_t = Some(ops[0]);
                }
                Some(spirv::Op::TypeFloat) if ops.len() >= 2 && ops[1] == 32 => {
                    float32_t = Some(ops[0]);
                }
                Some(spirv::Op::TypeVector) if ops.len() >= 3 && ops[2] == 4 => {
                    if Some(ops[1]) == uint32_t {
                        uint4_t = Some(ops[0]);
                    } else if Some(ops[1]) == float32_t {
                        float4_t = Some(ops[0]);
                    }
                }
                Some(spirv::Op::Constant) if ops.len() >= 3 => {
                    consts.insert(ops[1], ops[2]);
                }
                Some(spirv::Op::TypeArray) if ops.len() >= 3 => {
                    if let Some(&len) = consts.get(&ops[2]) {
                        if Some(ops[1]) == float32_t {
                            f32_lens.push(len);
                        } else if Some(ops[1]) == float4_t {
                            float4_lens.push(len);
                        } else if Some(ops[1]) == uint32_t {
                            u32_lens.push(len);
                        } else if Some(ops[1]) == uint4_t {
                            uint4_lens.push(len);
                        }
                    }
                }
                _ => {}
            }
            offset += wc;
        }
        (f32_lens, float4_lens, u32_lens, uint4_lens)
    }

    #[test]
    fn x1_gqa3_decode_attention_spirv_contracts() -> Result<(), Error> {
        for &use_subgroup in &[false, true] {
            let direct = attn_flash_gqa6_decode_uvec4_f16kv_with_subgroup(use_subgroup);
            let splitk = attn_flash_gqa6_decode_splitk_uvec4_f16kv_with_subgroup(use_subgroup);
            for words in [&direct, &splitk] {
                assert_valid_spirv_structure(words, Some(false));
                assert_eq!(shader_digest(words)?.len(), 64);
                assert_eq!(extract_local_size(words)?, [64, 1, 1]);
                let (f32_lens, _, _, _) = workgroup_array_lens_by_elem(words);
                if use_subgroup {
                    assert_eq!(f32_lens, Vec::<u32>::new());
                    assert_eq!(count_spirv_barriers(words), 0);
                } else {
                    assert_eq!(f32_lens, vec![192, 192]);
                    assert!(count_spirv_barriers(words) > 0);
                }
            }
            assert_ne!(shader_digest(&direct)?, shader_digest(&splitk)?);
        }
        assert_ne!(
            shader_digest(&attn_flash_gqa6_decode_uvec4_f16kv_with_subgroup(false))?,
            shader_digest(&attn_flash_gqa6_decode_uvec4_f16kv_with_subgroup(true))?
        );
        Ok(())
    }

    #[test]
    fn x1_dual_wave_h1024_and_vec4_basis_spirv_contracts() -> Result<(), Error> {
        for &pinned in &[false, true] {
            for &use_subgroup in &[false, true] {
                let expected_wg_f32_256 = if use_subgroup { 4 } else { 256 };
                let expected_wg_f32_512 = if use_subgroup { 8 } else { 512 };

                let q8k_256 =
                    add_rms_norm_hadamard1024_q8k_4plane_with_subgroup(pinned, use_subgroup);
                let q8k_512 =
                    add_rms_norm_hadamard1024_q8k_4plane_512_with_subgroup(pinned, use_subgroup);
                assert_valid_spirv_structure(&q8k_256, Some(false));
                assert_valid_spirv_structure(&q8k_512, Some(false));
                assert_eq!(extract_local_size(&q8k_256)?, [256, 1, 1]);
                assert_eq!(extract_local_size(&q8k_512)?, [256, 2, 1]);
                assert_ne!(shader_digest(&q8k_256)?, shader_digest(&q8k_512)?);

                let (f256, _, u256, _) = workgroup_array_lens_by_elem(&q8k_256);
                let (f512, _, u512, _) = workgroup_array_lens_by_elem(&q8k_512);
                assert_eq!(f256, vec![expected_wg_f32_256]);
                assert_eq!(u256, vec![1024]);
                assert_eq!(f512, vec![expected_wg_f32_512]);
                assert_eq!(u512, vec![2048]);

                for &native_scale in &[false, true] {
                    let q8_0_256 = add_rms_norm_hadamard1024_q8_0_with_subgroup(
                        pinned,
                        native_scale,
                        use_subgroup,
                    );
                    let q8_0_512 = add_rms_norm_hadamard1024_q8_0_512_with_subgroup(
                        pinned,
                        native_scale,
                        use_subgroup,
                    );
                    assert_valid_spirv_structure(&q8_0_256, Some(false));
                    assert_valid_spirv_structure(&q8_0_512, Some(false));
                    assert_eq!(extract_local_size(&q8_0_256)?, [256, 1, 1]);
                    assert_eq!(extract_local_size(&q8_0_512)?, [256, 2, 1]);
                    assert_ne!(shader_digest(&q8_0_256)?, shader_digest(&q8_0_512)?);

                    let (f0_256, _, u0_256, _) = workgroup_array_lens_by_elem(&q8_0_256);
                    let (f0_512, _, u0_512, _) = workgroup_array_lens_by_elem(&q8_0_512);
                    assert_eq!(f0_256, vec![expected_wg_f32_256]);
                    assert_eq!(u0_256, vec![1024]);
                    assert_eq!(f0_512, vec![expected_wg_f32_512]);
                    assert_eq!(u0_512, vec![2048]);
                }
            }
            let q8k_512_no_sub =
                add_rms_norm_hadamard1024_q8k_4plane_512_with_subgroup(pinned, false);
            let q8k_512_sub = add_rms_norm_hadamard1024_q8k_4plane_512_with_subgroup(pinned, true);
            assert!(count_spirv_barriers(&q8k_512_sub) < count_spirv_barriers(&q8k_512_no_sub));

            let basis_no_sub = fused_basis_hadamard1024_q8k_4plane_with_subgroup(pinned, false);
            let basis_sub = fused_basis_hadamard1024_q8k_4plane_with_subgroup(pinned, true);
            assert_valid_spirv_structure(&basis_no_sub, Some(false));
            assert_valid_spirv_structure(&basis_sub, Some(false));
            assert_eq!(extract_local_size(&basis_sub)?, [256, 1, 1]);
            assert!(count_spirv_barriers(&basis_sub) < count_spirv_barriers(&basis_no_sub));

            for &native_scale in &[false, true] {
                let basis_q8_no_sub =
                    fused_basis_hadamard1024_q8_0_with_subgroup(pinned, native_scale, false);
                let basis_q8_sub =
                    fused_basis_hadamard1024_q8_0_with_subgroup(pinned, native_scale, true);
                assert_valid_spirv_structure(&basis_q8_no_sub, Some(false));
                assert_valid_spirv_structure(&basis_q8_sub, Some(false));
                assert!(
                    count_spirv_barriers(&basis_q8_sub) < count_spirv_barriers(&basis_q8_no_sub)
                );

                let sw_q8_sub = swiglu_hadamard1024_q8_0_with_subgroup(pinned, native_scale, true);
                let ms_q8_sub =
                    mul_sigmoid_hadamard1024_q8_0_with_subgroup(pinned, native_scale, true);
                assert_eq!(count_spirv_barriers(&sw_q8_sub), 2);
                assert_eq!(count_spirv_barriers(&ms_q8_sub), 2);
            }
        }
        Ok(())
    }

    type GemmSmemSpec = (Vec<u32>, bool, Vec<u32>, Vec<u32>);

    #[test]
    fn prefill_tail_predicate_skips_dots_but_keeps_staging_barriers() {
        use spirv::Op;
        for words in [
            pq2_q8k_gemm_16tok_coalesced(true, true, false),
            pq2_q8k_gemm_32tok_coalesced(true, false, true),
            pq2_q8k_gemm_32tok_128x32_coalesced(true, true, false),
            ptq1_q8_0_gemm_16tok_coalesced(true, true),
            ptq1_q8_0_gemm_32tok_coalesced(true, false),
            pq2_q8_0_gemm_32tok_128x32_coalesced(true),
            q8_0_q8_0_gemm_32tok_128x32_coalesced(true),
        ] {
            assert_valid_spirv_structure(&words, Some(true));
            let mut offset = 5;
            let mut barriers = 0;
            let mut active_merge = None;
            let mut predicates = BTreeSet::new();
            while offset < words.len() {
                let header = words[offset];
                let len = usize::try_from(header >> 16).unwrap_or(0);
                let ops = &words[offset + 1..offset + len];
                match Op::from_u32(header & 0xffff) {
                    Some(Op::LogicalAnd) if barriers == 0 => {
                        predicates.insert(ops[1]);
                    }
                    Some(Op::BranchConditional)
                        if barriers == 1 && predicates.contains(&ops[0]) =>
                    {
                        assert!(active_merge.replace(ops[2]).is_none());
                    }
                    Some(Op::Label) if active_merge == Some(ops[0]) => active_merge = None,
                    Some(Op::SDot) => assert!(active_merge.is_some()),
                    Some(Op::ControlBarrier) => {
                        assert!(active_merge.is_none());
                        barriers += 1;
                    }
                    _ => {}
                }
                offset += len;
            }
            assert_eq!(barriers, 2);
        }
    }

    #[test]
    fn x1_double_buffered_16tok_gemm_spirv_contracts() -> Result<(), Error> {
        let mut gemm16_specs: Vec<GemmSmemSpec> = Vec::new();
        for use_sdot in [false, true] {
            for &pinned in &[false, true] {
                gemm16_specs.push((
                    pq2_q8k_gemm_16tok_coalesced(use_sdot, pinned, pinned),
                    use_sdot,
                    Vec::new(),
                    vec![272],
                ));
                gemm16_specs.push((
                    ptq1_q8_0_gemm_16tok_coalesced(use_sdot, pinned),
                    use_sdot,
                    vec![896],
                    Vec::new(),
                ));
            }
            gemm16_specs.push((
                pq2_q8_0_gemm_16tok_coalesced(use_sdot),
                use_sdot,
                Vec::new(),
                vec![272],
            ));
            gemm16_specs.push((
                q8_0_q8_0_gemm_16tok_coalesced(use_sdot),
                use_sdot,
                Vec::new(),
                vec![272],
            ));
        }
        for (words, use_sdot, expected_u32_smem, expected_uvec4_smem) in gemm16_specs {
            assert_valid_spirv_structure(&words, Some(use_sdot));
            assert_eq!(shader_digest(&words)?.len(), 64);
            assert_eq!(extract_local_size(&words)?, [64, 8, 1]);
            assert_eq!(count_spirv_barriers(&words), 2);
            let (f32_lens, _, u32_lens, uvec4_lens) = workgroup_array_lens_by_elem(&words);
            assert!(
                f32_lens.is_empty(),
                "double-buffered 16tok GEMM should not allocate f32 smem_act: {f32_lens:?}"
            );
            assert_eq!(u32_lens, expected_u32_smem);
            assert_eq!(uvec4_lens, expected_uvec4_smem);
        }
        assert_ne!(
            shader_digest(&pq2_q8_0_gemm_16tok_coalesced(false))?,
            shader_digest(&pq2_q8_0_gemm_16tok_coalesced(true))?
        );
        Ok(())
    }

    #[test]
    fn residual_project_f32_emits_valid_spirv_variants() -> Result<(), Error> {
        let no_sub = residual_project_f32_with_subgroup(false);
        let with_sub = residual_project_f32_with_subgroup(true);
        assert_valid_spirv_structure(&no_sub, Some(false));
        assert_valid_spirv_structure(&with_sub, Some(false));
        assert_eq!(extract_local_size(&no_sub)?, [WORKGROUP_X, 1, 1]);
        assert_eq!(extract_local_size(&with_sub)?, [WORKGROUP_X, 1, 1]);
        assert_ne!(shader_digest(&no_sub)?, shader_digest(&with_sub)?);
        assert_eq!(
            count_opcode(&no_sub, spirv::Op::GroupNonUniformShuffleXor),
            0
        );
        assert!(count_opcode(&with_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
        assert!(count_opcode(&no_sub, spirv::Op::Select) > 0);
        assert!(count_opcode(&no_sub, spirv::Op::FOrdGreaterThan) > 0);
        assert!(count_opcode(&no_sub, spirv::Op::ExtInst) > 0);
        Ok(())
    }

    #[test]
    fn residual_steer_v2_f32_emits_valid_spirv_variants() -> Result<(), Error> {
        let no_sub = residual_steer_v2_f32_with_subgroup(false);
        let with_sub = residual_steer_v2_f32_with_subgroup(true);
        assert_valid_spirv_structure(&no_sub, Some(false));
        assert_valid_spirv_structure(&with_sub, Some(false));
        assert_eq!(extract_local_size(&no_sub)?, [WORKGROUP_X, 1, 1]);
        assert_eq!(extract_local_size(&with_sub)?, [WORKGROUP_X, 1, 1]);
        assert_ne!(shader_digest(&no_sub)?, shader_digest(&with_sub)?);
        assert_eq!(
            count_opcode(&no_sub, spirv::Op::GroupNonUniformShuffleXor),
            0
        );
        assert!(count_opcode(&with_sub, spirv::Op::GroupNonUniformShuffleXor) > 0);
        let (f32_lens_no_sub, _, _, _) = workgroup_array_lens_by_elem(&no_sub);
        let (f32_lens_with_sub, _, _, _) = workgroup_array_lens_by_elem(&with_sub);
        assert_eq!(f32_lens_no_sub, vec![WORKGROUP_X; 7]);
        assert_eq!(f32_lens_with_sub, Vec::<u32>::new());
        Ok(())
    }

    #[test]
    fn banded_tile_coords_is_exact_bijection_with_tail_bands() {
        for row_tiles in [1_u32, 2, 3, 7, 8, 9, 10, 17, 25] {
            for tok_tiles in [1_u32, 2, 3, 4, 8] {
                for band_width in [1_u32, 4, 8] {
                    let total = usize::try_from(row_tiles * tok_tiles).unwrap_or(0);
                    let mut seen = vec![false; total];
                    let mut prev_band = 0_u32;
                    for wid_y in 0..row_tiles {
                        for wid_x in 0..tok_tiles {
                            let (tok_tile, rg) =
                                banded_tile_coords(wid_x, wid_y, row_tiles, tok_tiles, band_width);
                            assert!(tok_tile < tok_tiles);
                            assert!(rg < row_tiles);
                            let idx = usize::try_from(rg * tok_tiles + tok_tile).unwrap_or(0);
                            assert!(
                                !seen[idx],
                                "duplicate ({tok_tile}, {rg}) for {row_tiles}x{tok_tiles} B={band_width}"
                            );
                            seen[idx] = true;
                            if tok_tiles == 1 {
                                assert_eq!((tok_tile, rg), (0, wid_y));
                            }
                            let band = rg / band_width;
                            assert!(band >= prev_band);
                            prev_band = band;
                        }
                    }
                    assert!(seen.into_iter().all(|v| v));
                }
            }
        }
    }

    #[test]
    fn banded_32tok_gemm_spirv_contracts() -> Result<(), Error> {
        let mut gemm32_specs: Vec<GemmSmemSpec> = Vec::new();
        for use_sdot in [false, true] {
            for &pinned in &[false, true] {
                gemm32_specs.push((
                    pq2_q8k_gemm_32tok_coalesced(use_sdot, pinned, pinned),
                    use_sdot,
                    Vec::new(),
                    vec![272],
                ));
                gemm32_specs.push((
                    pq2_q8k_gemm_32tok_128x32_coalesced(use_sdot, pinned, pinned),
                    use_sdot,
                    Vec::new(),
                    vec![544],
                ));
                gemm32_specs.push((
                    ptq1_q8_0_gemm_32tok_coalesced(use_sdot, pinned),
                    use_sdot,
                    vec![896],
                    Vec::new(),
                ));
            }
            gemm32_specs.push((
                pq2_q8_0_gemm_32tok_coalesced(use_sdot),
                use_sdot,
                Vec::new(),
                vec![272],
            ));
            gemm32_specs.push((
                pq2_q8_0_gemm_32tok_128x32_coalesced(use_sdot),
                use_sdot,
                Vec::new(),
                vec![544],
            ));
            gemm32_specs.push((
                q8_0_q8_0_gemm_32tok_coalesced(use_sdot),
                use_sdot,
                Vec::new(),
                vec![272],
            ));
            gemm32_specs.push((
                q8_0_q8_0_gemm_32tok_128x32_coalesced(use_sdot),
                use_sdot,
                Vec::new(),
                vec![544],
            ));
        }
        for (words, use_sdot, expected_u32_smem, expected_uvec4_smem) in gemm32_specs {
            assert_valid_spirv_structure(&words, Some(use_sdot));
            assert_eq!(shader_digest(&words)?.len(), 64);
            assert_eq!(extract_local_size(&words)?, [64, 8, 1]);
            assert_eq!(count_spirv_barriers(&words), 2);
            let (f32_lens, _, u32_lens, uvec4_lens) = workgroup_array_lens_by_elem(&words);
            assert!(
                f32_lens.is_empty(),
                "double-buffered banded 32tok GEMM should not allocate f32 smem_act: {f32_lens:?}"
            );
            assert_eq!(u32_lens, expected_u32_smem);
            assert_eq!(uvec4_lens, expected_uvec4_smem);
        }
        assert_ne!(
            shader_digest(&pq2_q8k_gemm_32tok_coalesced(false, true, false))?,
            shader_digest(&pq2_q8k_gemm_32tok_coalesced(true, true, false))?
        );
        assert_ne!(
            shader_digest(&pq2_q8k_gemm_32tok_128x32_coalesced(false, true, false))?,
            shader_digest(&pq2_q8k_gemm_32tok_coalesced(false, true, false))?
        );
        assert_ne!(
            shader_digest(&pq2_q8_0_gemm_32tok_128x32_coalesced(false))?,
            shader_digest(&pq2_q8_0_gemm_32tok_128x32_coalesced(true))?
        );
        assert_ne!(
            shader_digest(&q8_0_q8_0_gemm_32tok_128x32_coalesced(false))?,
            shader_digest(&q8_0_q8_0_gemm_32tok_128x32_coalesced(true))?
        );
        assert_eq!(GEMM_L2_ROW_TILE_BAND, 4);
        Ok(())
    }

    #[test]
    fn gate_up_swiglu_splitk_and_ptq1_dual_cache_spirv_contracts() -> Result<(), Error> {
        for use_sdot in [false, true] {
            for &pinned_swiglu in &[false, true] {
                for &fused in &[false, true] {
                    let splitk = pq2_q8k_gate_up_swiglu_gemv_splitk(use_sdot, fused, pinned_swiglu);
                    let direct =
                        pq2_q8k_gate_up_swiglu_gemv_coalesced(use_sdot, fused, pinned_swiglu);
                    assert_valid_spirv_structure(&splitk, Some(use_sdot));
                    assert_valid_spirv_structure(&direct, Some(use_sdot));
                    assert_eq!(extract_local_size(&splitk)?, [64, 4, 1]);
                    assert_eq!(extract_local_size(&direct)?, [64, 1, 1]);
                    assert_eq!(count_spirv_barriers(&splitk), 1);
                    assert_eq!(count_spirv_barriers(&direct), 0);
                    let (f32_lens, _, u32_lens, uvec4_lens) = workgroup_array_lens_by_elem(&splitk);
                    assert_eq!(f32_lens, Vec::<u32>::new());
                    assert_eq!(u32_lens, vec![512]);
                    assert_eq!(uvec4_lens, Vec::<u32>::new());
                    assert_ne!(shader_digest(&splitk)?, shader_digest(&direct)?);
                }

                let pq2_q8_splitk = pq2_q8_0_gate_up_swiglu_gemv_splitk(use_sdot, pinned_swiglu);
                let pq2_q8_direct = pq2_q8_0_gate_up_swiglu_gemv_coalesced(use_sdot, pinned_swiglu);
                assert_valid_spirv_structure(&pq2_q8_splitk, Some(use_sdot));
                assert_valid_spirv_structure(&pq2_q8_direct, Some(use_sdot));
                assert_eq!(extract_local_size(&pq2_q8_splitk)?, [64, 4, 1]);
                assert_eq!(count_spirv_barriers(&pq2_q8_splitk), 1);
                assert_eq!(count_spirv_barriers(&pq2_q8_direct), 0);
                let (_, _, u32_lens, _) = workgroup_array_lens_by_elem(&pq2_q8_splitk);
                assert_eq!(u32_lens, vec![512]);
                assert_ne!(
                    shader_digest(&pq2_q8_splitk)?,
                    shader_digest(&pq2_q8_direct)?
                );

                for &pinned_4lane in &[false, true] {
                    let ptq1_splitk =
                        ptq1_q8_0_gate_up_swiglu_gemv_splitk(use_sdot, pinned_4lane, pinned_swiglu);
                    let ptq1_direct = ptq1_q8_0_gate_up_swiglu_gemv_coalesced(
                        use_sdot,
                        pinned_4lane,
                        pinned_swiglu,
                    );
                    let ptq1_4tok = ptq1_q8_0_gate_up_swiglu_4tok_coalesced(
                        use_sdot,
                        pinned_4lane,
                        pinned_swiglu,
                    );
                    for words in [&ptq1_splitk, &ptq1_direct, &ptq1_4tok] {
                        assert_valid_spirv_structure(words, Some(use_sdot));
                        assert_eq!(shader_digest(words)?.len(), 64);
                    }
                    assert_eq!(extract_local_size(&ptq1_splitk)?, [64, 4, 1]);
                    assert_eq!(count_spirv_barriers(&ptq1_splitk), 1);
                    assert_eq!(count_spirv_barriers(&ptq1_direct), 0);
                    let (_, _, u32_lens, _) = workgroup_array_lens_by_elem(&ptq1_splitk);
                    assert_eq!(u32_lens, vec![512]);
                    assert_ne!(shader_digest(&ptq1_splitk)?, shader_digest(&ptq1_direct)?);
                }
            }
        }
        Ok(())
    }

    fn strip_non_private_operand(
        words: &[u32],
        match_op: impl Fn(Option<spirv::Op>, usize) -> bool,
    ) -> Vec<u32> {
        let non_private_mask = spirv::MemoryAccess::NON_PRIVATE_POINTER.bits();
        let mut stripped = words.to_vec();
        let mut off = 5_usize;
        let mut stripped_any = false;
        while off < stripped.len() {
            let hdr = stripped[off];
            let wc = usize::try_from(hdr >> 16).unwrap_or(0);
            let op = spirv::Op::from_u32(hdr & 0xFFFF);
            if match_op(op, wc) && stripped[off + wc - 1] == non_private_mask {
                stripped[off + wc - 1] = 0;
                stripped_any = true;
                break;
            }
            off += wc;
        }
        assert!(stripped_any);
        stripped
    }

    #[test]
    fn snapdragon_gpu_ports_spirv_validation_and_coopmat_rules() -> Result<(), Error> {
        for use_subgroup in [false, true] {
            let v_splitk = attn_flash_gqa6_verify_splitk_f16kv_with_subgroup(use_subgroup);
            assert_valid_spirv_structure(&v_splitk, Some(false));
            assert_eq!(extract_local_size(&v_splitk)?, [64, 1, 1]);

            let softmax_short = soft_max_short_f32(use_subgroup);
            let sumrows_short = sum_rows_short_f32(use_subgroup);
            assert_valid_spirv_structure(&softmax_short, Some(false));
            assert_valid_spirv_structure(&sumrows_short, Some(false));
            assert_eq!(extract_local_size(&softmax_short)?, [64, 1, 1]);
            assert_eq!(extract_local_size(&sumrows_short)?, [64, 1, 1]);

            let gdn_replay = gdn_scan_batched_4row_d128_vec4_replay_f32_with_subgroup(use_subgroup);
            assert_valid_spirv_structure(&gdn_replay, Some(false));
            assert_eq!(extract_local_size(&gdn_replay)?, [32, 4, 1]);
        }

        let v_combine = attn_flash_verify_combine_f32();
        assert_valid_spirv_structure(&v_combine, Some(false));
        assert_ne!(
            shader_digest(&v_combine)?,
            shader_digest(&attn_flash_decode_combine_f32())?
        );

        for use_sdot in [false, true] {
            for &fused in &[false, true] {
                for &has_residual in &[false, true] {
                    for lpr_log2 in 0_u32..=2 {
                        for max_tokens in [4_u32, 8_u32] {
                            let mcr = pq2_q8k_verify_mcr_gemv(
                                use_sdot,
                                fused,
                                has_residual,
                                lpr_log2,
                                max_tokens,
                            );
                            assert_valid_spirv_structure(&mcr, Some(use_sdot));
                            assert_eq!(extract_local_size(&mcr)?, [64, 1, 1]);
                        }
                    }
                }
            }
        }

        let pack_b = pack_b_f16_coopmat();
        assert_valid_spirv_structure(&pack_b, Some(false));
        for &(m, n, k, acc_f32) in &[(16_u32, 16, 16, false), (8, 8, 16, true)] {
            let cm = pq2_q8k_gemm_coopmat_f16(m, n, k, acc_f32);
            assert_valid_spirv_structure(&cm, Some(false));
            assert_eq!(extract_local_size(&cm)?, [64, 1, 1]);
            // Verify CoopMat only calls load_pq2_weight_block once per row per blk (never inside k_sub)
            // by checking that all Workgroup/StorageBuffer loads/stores carry NonPrivatePointer and
            // that stripping NonPrivatePointer from any OpLoad/OpStore/OpCooperativeMatrix* fails validation.
            let stripped_non_private = strip_non_private_operand(&cm, |op, _| {
                matches!(
                    op,
                    Some(
                        spirv::Op::CooperativeMatrixLoadKHR | spirv::Op::CooperativeMatrixStoreKHR
                    )
                )
            });
            assert!(validate_spirv_module(&stripped_non_private, None).is_err());

            let stripped_store =
                strip_non_private_operand(&cm, |op, wc| op == Some(spirv::Op::Store) && wc == 4);
            assert!(validate_spirv_module(&stripped_store, None).is_err());

            // Verify zero OpUDiv and only 3 total OpControlBarrier instructions (2 in K-block loop
            // + 1 after coop_matrix_store) instead of 17 per K-block.
            let mut cursor = 5_usize;
            let mut udiv_count = 0_usize;
            let mut barrier_count = 0_usize;
            while cursor < cm.len() {
                let header = cm[cursor];
                let width = usize::try_from(header >> 16).unwrap_or(1).max(1);
                match spirv::Op::from_u32(header & 0xffff) {
                    Some(spirv::Op::UDiv) => udiv_count += 1,
                    Some(spirv::Op::ControlBarrier) => barrier_count += 1,
                    _ => {}
                }
                cursor += width;
            }
            assert_eq!(udiv_count, 0, "expected zero OpUDiv for power-of-two tiles");
            assert_eq!(
                barrier_count, 3,
                "expected 2 barriers per K-block + 1 store barrier"
            );
        }

        // Negative validation: reject unknown OpExtension strings and Vulkan memory model
        // without Capability::VulkanMemoryModel.
        let mut bad_ext = pack_b_f16_coopmat();
        let insert_at = 5 + 3 * 2;
        let mut ext_words = Vec::new();
        let bogus = encode_string("SPV_BOGUS_unknown");
        push_inst(&mut ext_words, spirv::Op::Extension, &bogus);
        bad_ext.splice(insert_at..insert_at, ext_words);
        assert!(validate_spirv_module(&bad_ext, None).is_err());

        let mut bad_vmm = pq2_q8k_gemm_coopmat_f16(16, 16, 16, false);
        for word in &mut bad_vmm {
            if *word == spirv::Capability::VulkanMemoryModel.word() {
                *word = spirv::Capability::Shader.word();
            }
        }
        assert!(validate_spirv_module(&bad_vmm, None).is_err());

        for use_sdot in [false, true] {
            for pinned in [false, true] {
                let words = ptq1_q8_0_gemm_32tok_128x32_coalesced(use_sdot, pinned);
                assert_valid_spirv_structure(&words, Some(use_sdot));
                assert_eq!(extract_local_size(&words)?, [64, 8, 1]);
            }
        }
        Ok(())
    }

    #[test]
    fn push_inst_rejects_word_count_overflow_without_silent_truncation() {
        let mut out = Vec::new();
        let max_operands = vec![1_u32; usize::from(u16::MAX) - 1];
        assert!(try_push_inst(&mut out, spirv::Op::TypeStruct, &max_operands).is_ok());
        assert_eq!(out.len(), usize::from(u16::MAX));
        assert_eq!(out[0] >> 16, u32::from(u16::MAX));

        let overflow_operands = vec![1_u32; usize::from(u16::MAX)];
        let mut err_out = Vec::new();
        assert!(try_push_inst(&mut err_out, spirv::Op::TypeStruct, &overflow_operands).is_err());
        assert_eq!(err_out, Vec::<u32>::new());

        push_inst(&mut err_out, spirv::Op::TypeStruct, &overflow_operands);
        assert_eq!(err_out, vec![0]);

        let mut invalid_mod = pq2_q8k_gemv(false, false);
        invalid_mod.extend_from_slice(&err_out);
        assert!(validate_spirv_module(&invalid_mod, None).is_err());
    }

    fn total_workgroup_bytes(words: &[u32]) -> usize {
        use std::collections::HashMap;
        let mut type_bytes: HashMap<u32, usize> = HashMap::new();
        let mut const_u32: HashMap<u32, u32> = HashMap::new();
        let mut wg_ptr_pointee: HashMap<u32, u32> = HashMap::new();
        let mut total = 0_usize;
        let wg_sc = spirv::StorageClass::Workgroup.word();
        let mut offset = 5_usize;
        while offset < words.len() {
            let header = words[offset];
            let wc = usize::try_from(header >> 16).unwrap_or(1).max(1);
            if offset + wc > words.len() {
                break;
            }
            let op = spirv::Op::from_u32(header & 0xFFFF);
            let ops = &words[offset + 1..offset + wc];
            match op {
                Some(spirv::Op::TypeInt | spirv::Op::TypeFloat) if ops.len() >= 2 => {
                    let bytes = usize::try_from(ops[1] / 8).unwrap_or(0);
                    type_bytes.insert(ops[0], bytes);
                }
                Some(spirv::Op::TypeVector) if ops.len() >= 3 => {
                    if let Some(&elem_b) = type_bytes.get(&ops[1]) {
                        let count = usize::try_from(ops[2]).unwrap_or(0);
                        type_bytes.insert(ops[0], elem_b.saturating_mul(count));
                    }
                }
                Some(spirv::Op::Constant) if ops.len() >= 3 => {
                    const_u32.insert(ops[1], ops[2]);
                }
                Some(spirv::Op::TypeArray) if ops.len() >= 3 => {
                    if let (Some(&elem_b), Some(&len)) =
                        (type_bytes.get(&ops[1]), const_u32.get(&ops[2]))
                    {
                        let len_us = usize::try_from(len).unwrap_or(0);
                        type_bytes.insert(ops[0], elem_b.saturating_mul(len_us));
                    }
                }
                Some(spirv::Op::TypePointer) if ops.len() >= 3 && ops[1] == wg_sc => {
                    wg_ptr_pointee.insert(ops[0], ops[2]);
                }
                Some(spirv::Op::Variable) if ops.len() >= 3 && ops[2] == wg_sc => {
                    if let Some(&pointee) = wg_ptr_pointee.get(&ops[0])
                        && let Some(&bytes) = type_bytes.get(&pointee)
                    {
                        total = total.saturating_add(bytes);
                    }
                }
                _ => {}
            }
            offset += wc;
        }
        total
    }

    #[test]
    fn fused_gate_up_swiglu_h1024_decode_shaders_validate_and_fit_lds() -> Result<(), Error> {
        for use_sdot in [false, true] {
            for pinned in [false, true] {
                for wave64 in [false, true] {
                    let pq2 = pq2_q8k_gate_up_swiglu_h1024_q8k_decode(use_sdot, pinned, wave64);
                    assert_valid_spirv_structure(&pq2, Some(use_sdot));
                    assert_eq!(extract_local_size(&pq2)?, [256, 1, 1]);
                    assert_eq!(total_workgroup_bytes(&pq2), 4_096);
                    assert!(total_workgroup_bytes(&pq2) <= 32_768);

                    let ptq1 =
                        ptq1_q8_0_gate_up_swiglu_h1024_q8_0_decode(use_sdot, pinned, pinned, wave64);
                    assert_valid_spirv_structure(&ptq1, Some(use_sdot));
                    assert_eq!(extract_local_size(&ptq1)?, [256, 1, 1]);
                    assert_eq!(total_workgroup_bytes(&ptq1), 4_096);
                    assert!(total_workgroup_bytes(&ptq1) <= 32_768);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ptq1_coopmat_gemm_validates_and_fits_lds() -> Result<(), Error> {
        for (m, n, k, acc_f32, expected_lds) in [
            (16, 16, 16, false, 8_704),
            (16, 16, 16, true, 9_216),
            (16, 32, 16, true, 14_336),
            (32, 32, 16, true, 20_480),
        ] {
            let cm = ptq1_q8_0_gemm_coopmat_f16(m, n, k, acc_f32);
            assert_valid_spirv_structure(&cm, Some(false));
            assert_eq!(extract_local_size(&cm)?, [64, 1, 1]);
            let lds = total_workgroup_bytes(&cm);
            assert_eq!(lds, expected_lds);
            assert!(lds <= 32_768);
            let mut cursor = 5_usize;
            let mut udiv_count = 0_usize;
            let mut barrier_count = 0_usize;
            while cursor < cm.len() {
                let header = cm[cursor];
                let width = usize::try_from(header >> 16).unwrap_or(1).max(1);
                match spirv::Op::from_u32(header & 0xffff) {
                    Some(spirv::Op::UDiv) => udiv_count += 1,
                    Some(spirv::Op::ControlBarrier) => barrier_count += 1,
                    _ => {}
                }
                cursor += width;
            }
            assert_eq!(udiv_count, 0, "expected zero OpUDiv for power-of-two tiles");
            assert_eq!(barrier_count, 3, "expected 2 K-block barriers + 1 store barrier");
        }
        Ok(())
    }

    #[test]
    fn gdn_wy_chunk_d128_validates_and_fits_lds() -> Result<(), Error> {
        for (wave64, expected_lds) in [(false, 20_672), (true, 20_160)] {
            let words = gdn_wy_chunk_d128_f32_with_subgroup(wave64);
            assert_valid_spirv_structure(&words, Some(false));
            assert_eq!(extract_local_size(&words)?, [32, 4, 1]);
            let lds = total_workgroup_bytes(&words);
            assert_eq!(lds, expected_lds);
            assert!(lds <= 32_768);
        }
        Ok(())
    }
}
