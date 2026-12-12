//! One immutable file carries the exact schema-2 artifacts, without nested
//! paths or an expanded tree of all factor coefficients.

use super::{
    BTreeSet, CompensationArtifact, Deserialize, Hasher, LayerFfnCompaction,
    MAX_COMPENSATION_BYTES, Representation, Result, canonical_digest, invalid, push_sha256_hex,
    validate_compensation,
};
use serde::de;
use serde_json::value::RawValue;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RecoverySet<'a> {
    schema_version: u32,
    kind: &'a str,
    compacted_plan_sha256: &'a str,
    #[serde(borrow, deserialize_with = "read_sites")]
    sites: Vec<RecoverySite<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RecoverySite<'a> {
    artifact_sha256: &'a str,
    replay_receipt_sha256: &'a str,
    #[serde(borrow)]
    artifact: &'a RawValue,
}

fn read_sites<'de, D: de::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<RecoverySite<'de>>, D::Error> {
    struct Sites;
    impl<'de> de::Visitor<'de> for Sites {
        type Value = Vec<RecoverySite<'de>>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("2..=64 FFN recovery sites")
        }
        fn visit_seq<A: de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut sites = Vec::new();
            while let Some(site) = seq.next_element()? {
                if sites.len() == 64 {
                    return Err(de::Error::custom("too many FFN recovery sites"));
                }
                sites.push(site);
            }
            Ok(sites)
        }
    }
    d.deserialize_seq(Sites)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Plan {
    schema_version: u32,
    weight_representation: String,
    sites: Vec<Site>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Site {
    layer: usize,
    omitted_groups: Vec<usize>,
    recovery_rank: usize,
}

fn digest(bytes: &[u8]) -> Result<String> {
    let mut hash = Hasher::new()?;
    hash.update(bytes)?;
    let mut hex = String::new();
    push_sha256_hex(hash, &mut hex)?;
    Ok(hex)
}

pub(super) fn is_single_site(bytes: &[u8]) -> bool {
    #[derive(Deserialize)]
    struct Header {
        #[serde(rename = "schemaVersion")]
        version: u32,
    }
    u64::try_from(bytes.len()).is_ok_and(|size| size <= MAX_COMPENSATION_BYTES)
        && serde_json::from_slice::<Header>(bytes).is_ok_and(|header| header.version == 2)
}

pub(super) fn attach(
    layers: &mut [LayerFfnCompaction],
    plan_bytes: &[u8],
    bytes: &[u8],
    representation: Representation,
) -> Result<()> {
    // The generic plan parser has already checked the representation, groups
    // and unique layers. A recovery set also requires explicit effective ranks.
    let plan: Plan = serde_json::from_slice(plan_bytes)?;
    let set: RecoverySet<'_> = serde_json::from_slice(bytes)?;
    if !bytes.starts_with(b"{")
        || set.schema_version != 3
        || set.kind != "experimental-structured-ffn-recovery-set-v1"
        || set.compacted_plan_sha256 != digest(plan_bytes)?
        || set.sites.len() < 2
        || plan.schema_version != 1
        || plan.weight_representation.is_empty()
        || plan.sites.len() != layers.len()
        || layers.len() > 64
        || layers.windows(2).any(|pair| pair[0].layer >= pair[1].layer)
    {
        return Err(invalid("invalid or mismatched FFN recovery set and plan"));
    }
    let mut members = set.sites.into_iter();
    let mut seen = BTreeSet::new();
    let mut common = None;
    for (entry, site) in layers.iter_mut().zip(plan.sites) {
        if entry.layer >= 64
            || entry.layer != site.layer
            || entry.omitted_groups != site.omitted_groups
        {
            return Err(invalid("FFN recovery set layer differs from plan"));
        }
        if site.recovery_rank == 0 {
            continue;
        }
        let member = members
            .next()
            .ok_or_else(|| invalid("missing FFN recovery site"))?;
        let payload = member.artifact.get().as_bytes();
        if u64::try_from(payload.len())? > MAX_COMPENSATION_BYTES
            || !payload.starts_with(b"{")
            || !canonical_digest(member.replay_receipt_sha256)
            || !seen.insert(member.replay_receipt_sha256)
            || !seen.insert(member.artifact_sha256)
            || digest(payload)? != member.artifact_sha256
        {
            return Err(invalid("invalid, duplicate or changed FFN recovery site"));
        }
        let artifact: CompensationArtifact = serde_json::from_slice(payload)?;
        let profile = (
            artifact.source.clone(),
            artifact.omission["signIdentity"].clone(),
        );
        if common.as_ref().is_some_and(|expected| expected != &profile)
            || artifact.source["weightRepresentation"] != representation.name()
            || artifact.rank != site.recovery_rank
            || artifact.omission["retainedAdapterPolicy"]
                != "zero-omitted-original-hidden-before-standard-adapter"
        {
            return Err(invalid(
                "FFN recovery set changes source, signs, adapter policy or rank",
            ));
        }
        common = Some(profile);
        let (layer, omitted, compensation) = validate_compensation(artifact, representation)?;
        if entry.layer != layer || entry.omitted_groups != omitted {
            return Err(invalid("FFN recovery site differs from compacted plan"));
        }
        entry.compensation = Some(compensation);
    }
    if members.next().is_some() {
        return Err(invalid("surplus recovery site in FFN set"));
    }
    Ok(())
}
