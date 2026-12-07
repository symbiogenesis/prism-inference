//! Exact immutable identities for the explicitly selected private service profile.

use bonsai_prism_runtime::{
    graph::KvCachePolicy,
    model::swift::{self, Representation},
    runtime::PromptReuse,
    swift_session::{CpuPrefill, CpuSpeculation},
};
use serde_json::{Value, json};
use std::sync::Arc;

use super::{Placement, WorkerOptions};

/// Model-thread observations frozen after accelerator initialization completes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) enum ProjectionStartup {
    #[default]
    Cpu,
    External(Arc<str>),
    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc")),
        allow(
            dead_code,
            reason = "Only Windows ARM64 initializes a native Hexagon executor; other targets retain the wire-validation controls."
        )
    )]
    NativeQ2 {
        resident_tensors: u64,
        resident_weight_bytes: u64,
        host_metadata_bytes: usize,
    },
    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc")),
        allow(
            dead_code,
            reason = "Only Windows ARM64 initializes a native Hexagon executor; other targets retain the wire-validation controls."
        )
    )]
    NativeQ2Partial {
        architecture: u32,
        resident_tensors: u64,
        resident_weight_bytes: u64,
        host_metadata_bytes: usize,
    },
    #[cfg_attr(
        not(windows),
        allow(
            dead_code,
            reason = "Only Windows builds initialize the Adreno Vulkan projection executor."
        )
    )]
    AdrenoVulkan {
        identity: Arc<str>,
        resident_tensors: u64,
        resident_weight_bytes: u64,
        compact_sampled_top_k: bool,
    },
    #[cfg_attr(
        not(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc")),
        allow(
            dead_code,
            reason = "Only Windows ARM64 builds initialize the Hexagon + Adreno Vulkan composite executor."
        )
    )]
    Composite {
        identity: Arc<str>,
        plan_identity: Arc<str>,
        htp_architecture: u32,
        adreno_identity_sha256: Arc<str>,
        npu: CompositeComponentStartup,
        gpu: CompositeComponentStartup,
        host_metadata_bytes: usize,
        serial_hybrid_prefill: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct CompositeComponentStartup {
    pub executor_identity: Arc<str>,
    pub layers: usize,
    pub resident_tensors: u64,
    pub resident_weight_bytes: u64,
}

impl CompositeComponentStartup {
    fn valid(&self) -> bool {
        valid_ascii_graphic_identity(&self.executor_identity)
            && self.layers > 0
            && self.resident_tensors > 0
            && self.resident_weight_bytes > 0
    }
}

fn valid_ascii_graphic_identity(identity: &str) -> bool {
    !identity.is_empty()
        && identity.len() <= 256
        && identity.bytes().all(|byte| byte.is_ascii_graphic())
}

impl ProjectionStartup {
    pub(super) fn valid(&self, placement: Placement) -> bool {
        match self {
            Self::Cpu => matches!(placement, Placement::Auto | Placement::Cpu),
            Self::External(identity) => {
                placement == Placement::Auto && valid_ascii_graphic_identity(identity)
            }
            Self::NativeQ2 {
                resident_tensors,
                resident_weight_bytes,
                host_metadata_bytes,
            } => {
                placement == Placement::Auto
                    && *resident_tensors == 168
                    && *resident_weight_bytes == 2_888_663_040
                    && (1..=524_288).contains(host_metadata_bytes)
            }
            Self::NativeQ2Partial {
                architecture,
                resident_tensors,
                resident_weight_bytes,
                host_metadata_bytes,
            } => {
                placement == Placement::Auto
                    && matches!(*architecture, 73 | 81)
                    && (1..168).contains(resident_tensors)
                    && (1..2_888_663_040).contains(resident_weight_bytes)
                    && (1..=524_288).contains(host_metadata_bytes)
            }
            Self::AdrenoVulkan {
                identity,
                resident_tensors,
                resident_weight_bytes,
                ..
            } => {
                placement == Placement::Vulkan
                    && valid_ascii_graphic_identity(identity)
                    && *resident_tensors >= 1
                    && *resident_weight_bytes >= 1
            }
            Self::Composite {
                identity,
                plan_identity,
                htp_architecture,
                adreno_identity_sha256,
                npu,
                gpu,
                host_metadata_bytes,
                ..
            } => {
                placement == Placement::Composite
                    && valid_ascii_graphic_identity(identity)
                    && valid_ascii_graphic_identity(plan_identity)
                    && matches!(*htp_architecture, 73 | 81)
                    && adreno_identity_sha256.len() == 64
                    && adreno_identity_sha256
                        .bytes()
                        .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
                    && npu.valid()
                    && gpu.valid()
                    && npu.layers.checked_add(gpu.layers).is_some()
                    && npu
                        .resident_tensors
                        .checked_add(gpu.resident_tensors)
                        .is_some()
                    && npu
                        .resident_weight_bytes
                        .checked_add(gpu.resident_weight_bytes)
                        .is_some()
                    && (1..=524_288).contains(host_metadata_bytes)
            }
        }
    }

    pub(super) const fn serial_hybrid_prefill(&self) -> bool {
        matches!(
            self,
            Self::Composite {
                serial_hybrid_prefill: true,
                ..
            }
        )
    }

    pub(super) const fn compact_sampled_top_k(&self) -> bool {
        matches!(
            self,
            Self::AdrenoVulkan {
                compact_sampled_top_k: true,
                ..
            }
        )
    }

    /// Verify requested trials against initialized model-thread facts. An
    /// ignored or unexpectedly active option must not produce readiness.
    pub(super) const fn matches_options(&self, options: &WorkerOptions) -> bool {
        self.serial_hybrid_prefill() == options.serial_hybrid_prefill
            && self.compact_sampled_top_k() == options.vulkan_compact_sampled_top_k
    }

    fn readiness(&self, placement: Placement) -> Value {
        let (effective, identity, tensors, weights, metadata) = match self {
            Self::Cpu => ("cpu", None, 0, 0, 0),
            Self::External(identity) => ("external", Some(identity.as_ref()), 0, 0, 0),
            Self::NativeQ2 {
                resident_tensors,
                resident_weight_bytes,
                host_metadata_bytes,
            } => (
                "hexagon-native-q2",
                Some("hexagon-hvx-native-q2-resident-v1-experimental"),
                *resident_tensors,
                *resident_weight_bytes,
                *host_metadata_bytes,
            ),
            Self::NativeQ2Partial {
                architecture,
                resident_tensors,
                resident_weight_bytes,
                host_metadata_bytes,
            } => (
                "hexagon-native-q2-partial",
                match *architecture {
                    73 => Some("hexagon-v73-hvx-native-q2-partial-v1-experimental"),
                    _ => Some("hexagon-v81-hvx-native-q2-partial-v1-experimental"),
                },
                *resident_tensors,
                *resident_weight_bytes,
                *host_metadata_bytes,
            ),
            Self::AdrenoVulkan {
                identity,
                resident_tensors,
                resident_weight_bytes,
                ..
            } => (
                "adreno-vulkan",
                Some(identity.as_ref()),
                *resident_tensors,
                *resident_weight_bytes,
                0,
            ),
            Self::Composite {
                identity,
                npu,
                gpu,
                host_metadata_bytes,
                ..
            } => (
                "composite-hexagon-vulkan",
                Some(identity.as_ref()),
                npu.resident_tensors.saturating_add(gpu.resident_tensors),
                npu.resident_weight_bytes
                    .saturating_add(gpu.resident_weight_bytes),
                *host_metadata_bytes,
            ),
        };
        let requested = match placement {
            Placement::Auto => "auto",
            Placement::Cpu => "cpu",
            Placement::Vulkan => "vulkan",
            Placement::Composite => "composite",
        };
        json!({
            "schema_version": 1,
            "requested": requested,
            "effective": effective,
            "identity": identity,
            "resident_tensors": tensors,
            "resident_weight_bytes": weights,
            "host_metadata_bytes": metadata,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExtraLoraProfile {
    pub id: usize,
    pub sha256_prefix: Arc<str>,
    pub max_rank: u16,
    pub sparse_a_active: bool,
}

#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "ModelProfile aggregates independent runtime capability flags for /v1/models readiness."
)]
pub(super) struct ModelProfile {
    pub placement: Placement,
    pub projection_startup: ProjectionStartup,
    pub representation: Representation,
    pub daisyrose_adapter: bool,
    pub daisyrose_adapter_sha256: Option<Arc<str>>,
    pub daisyrose_adapter_max_rank: Option<u16>,
    pub extra_lora_adapters: Vec<ExtraLoraProfile>,
    pub compacted_ffn_active: bool,
    pub supports_compact_top_k_one: bool,
    pub residual_projection: bool,
    pub residual_projection_is_v2: bool,
    pub residual_projection_sha256: Option<Arc<str>>,
    pub vision: bool,
    pub mmproj_sha256: Option<&'static str>,
    pub image_max_tokens: Option<usize>,
    pub prompt_reuse: PromptReuse,
    pub prompt_reuse_checkpoints: usize,
    pub row_workers: usize,
    pub context_tokens: usize,
    pub kv_cache: KvCachePolicy,
    pub cpu_prefill: Option<CpuPrefill>,
    pub cpu_speculation: Option<CpuSpeculation>,
    pub startup_graph_identity: Option<Arc<str>>,
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self {
            placement: Placement::Auto,
            projection_startup: ProjectionStartup::default(),
            representation: Representation::default(),
            daisyrose_adapter: false,
            daisyrose_adapter_sha256: None,
            daisyrose_adapter_max_rank: None,
            extra_lora_adapters: Vec::new(),
            compacted_ffn_active: false,
            supports_compact_top_k_one: false,
            residual_projection: false,
            residual_projection_is_v2: false,
            residual_projection_sha256: None,
            vision: false,
            mmproj_sha256: None,
            image_max_tokens: None,
            prompt_reuse: PromptReuse::default(),
            prompt_reuse_checkpoints: 1,
            row_workers: 1,
            context_tokens: swift::CONTEXT_TOKENS,
            kv_cache: KvCachePolicy::F16,
            cpu_prefill: None,
            cpu_speculation: None,
            startup_graph_identity: None,
        }
    }
}

impl ModelProfile {
    pub(super) fn composite_placement(&self) -> Value {
        let ProjectionStartup::Composite {
            identity,
            plan_identity,
            htp_architecture,
            adreno_identity_sha256,
            npu,
            gpu,
            host_metadata_bytes,
            ..
        } = &self.projection_startup
        else {
            return json!({"schema_version": 1, "composite_placement": null});
        };
        json!({
            "schema_version": 1,
            "composite_placement": {
                "identity": identity.as_ref(),
                "plan_identity": plan_identity.as_ref(),
                "model_sha256": self.representation.model_sha256(),
                "hexagon": {
                    "htp_architecture": htp_architecture,
                    "executor_identity": npu.executor_identity.as_ref(),
                    "first_layer": 0,
                    "layers": npu.layers,
                    "resident_tensors": npu.resident_tensors,
                    "resident_weight_bytes": npu.resident_weight_bytes,
                    "host_metadata_bytes": host_metadata_bytes,
                },
                "adreno_vulkan": {
                    "device_identity_sha256": adreno_identity_sha256.as_ref(),
                    "executor_identity": gpu.executor_identity.as_ref(),
                    "first_layer": npu.layers,
                    "layers": gpu.layers,
                    "resident_tensors": gpu.resident_tensors,
                    "resident_weight_bytes": gpu.resident_weight_bytes,
                },
            },
        })
    }

    fn apply_placement_readiness(&self, model: &mut Value) {
        match self.placement {
            Placement::Auto => {}
            Placement::Cpu => {
                model["placement"] = json!("cpu");
                model["projection_backend"] = json!("cpu");
            }
            Placement::Vulkan => {
                model["placement"] = json!("vulkan");
                model["projection_backend"] = json!("adreno-vulkan");
                if self.projection_startup.compact_sampled_top_k() {
                    model["vulkan_compact_sampled_top_k"] = json!(true);
                }
                if self.supports_compact_top_k_one {
                    model["supports_compact_top_k_one"] = json!(true);
                }
            }
            Placement::Composite => {
                model["placement"] = json!("composite");
                model["projection_backend"] = json!("composite-hexagon-vulkan");
                if self.projection_startup.serial_hybrid_prefill() {
                    model["serial_hybrid_prefill"] = json!(true);
                }
            }
        }
    }

    pub(super) fn readiness(&self, seed: u32) -> Value {
        let mut model = json!({
            "id": self.representation.model_id(),
            "object": "model", "model_sha256": self.representation.model_sha256(),
            "template_sha256": swift::TEMPLATE_SHA256, "runtime": "prism-inference",
            "supports_cognitive_controls": self.placement != Placement::Vulkan,
            "context_tokens": self.context_tokens, "seed": seed,
            "row_workers": self.row_workers,
            "startup_projection": self.projection_startup.readiness(self.placement),
        });
        self.apply_placement_readiness(&mut model);
        model["weight_representation"] = json!(self.representation.name());
        if self.daisyrose_adapter {
            model["supports_daisyrose_scale"] = json!(true);
            model["daisyrose_scale_range"] = json!([0, 2]);
            model["daisyrose_adapter_sha256"] = json!(self.daisyrose_adapter_sha256.as_deref());
            model["daisyrose_adapter_max_rank"] = json!(self.daisyrose_adapter_max_rank);
        }
        if !self.extra_lora_adapters.is_empty() {
            model["extra_lora_adapters"] = Value::Array(
                self.extra_lora_adapters
                    .iter()
                    .map(|entry| {
                        json!({
                            "id": entry.id,
                            "sha256_prefix": entry.sha256_prefix.as_ref(),
                            "max_rank": entry.max_rank,
                            "sparse_a_active": entry.sparse_a_active,
                        })
                    })
                    .collect(),
            );
        }
        if self.compacted_ffn_active {
            model["compacted_ffn_active"] = json!(true);
        }
        if self.residual_projection {
            model["supports_residual_projection"] = json!(true);
            model["residual_projection_scale_range"] = json!([0, 2]);
            model["residual_projection_sha256"] = json!(self.residual_projection_sha256.as_deref());
            model["residual_projection_is_v2"] = json!(self.residual_projection_is_v2);
        }
        if self.vision {
            model["vision"] = json!(true);
            model["mmproj_sha256"] = json!(self.mmproj_sha256.unwrap_or(swift::MMPROJ_SHA256));
            if let Some(max_tokens) = self.image_max_tokens {
                model["image_max_tokens"] = json!(max_tokens);
            }
        }
        match self.prompt_reuse {
            PromptReuse::Disabled => {}
            PromptReuse::Latest => model["prompt_reuse"] = json!("latest"),
            PromptReuse::PromptEndAndLatest => {
                model["prompt_reuse"] = json!("prompt-end-and-latest");
            }
        }
        if self.prompt_reuse_checkpoints > 1 {
            model["prompt_reuse_checkpoints"] = json!(self.prompt_reuse_checkpoints);
        }
        if self.kv_cache != KvCachePolicy::F16 {
            model["kv_cache"] = json!(self.kv_cache.name());
        }
        if let Some(prefill) = self.cpu_prefill {
            model["cpu_prefill_tokens"] = json!(prefill.tokens());
            model["cpu_prefill_scratch_bytes"] = json!(prefill.scratch_bytes());
            if prefill.chunkwise_gdn() {
                model["cpu_prefill_gdn"] = json!("wy-f32");
            }
        }
        if let Some(speculation) = self.cpu_speculation {
            model["cpu_speculative_tokens"] = json!(speculation.tokens());
            model["cpu_verification_scratch_bytes"] =
                json!(speculation.verification_scratch_bytes());
            model["cpu_speculative_checkpoint_bytes"] = json!(speculation.checkpoint_bytes());
        }
        if self.kv_cache != KvCachePolicy::F16 || self.cpu_prefill.is_some() {
            // Adapter scales may change between requests. This records the
            // actual startup graph, never a claim about its current scale.
            model["startup_graph_identity"] = json!(self.startup_graph_identity.as_deref());
        }
        json!({"data": [model]})
    }

    /// Renders `/v1/models` readiness metadata with an explicit prefill worker count.
    pub(super) fn readiness_with_prefill_row_workers(
        &self,
        seed: u32,
        prefill_row_workers: usize,
    ) -> Value {
        let mut payload = self.readiness(seed);
        if let Some(model) = payload["data"].get_mut(0) {
            model["prefill_row_workers"] = json!(prefill_row_workers);
        }
        payload
    }
}

#[cfg(test)]
mod tests {
    use super::{ModelProfile, Placement};

    #[test]
    fn readiness_advertises_compact_top_one_only_for_vulkan() {
        let mut profile = ModelProfile::default();
        assert!(
            profile.readiness(42)["data"][0]
                .get("supports_compact_top_k_one")
                .is_none()
        );
        profile.placement = Placement::Vulkan;
        assert!(
            profile.readiness(42)["data"][0]
                .get("supports_compact_top_k_one")
                .is_none()
        );
        profile.supports_compact_top_k_one = true;
        let ready = profile.readiness(42);
        assert_eq!(ready["data"][0]["supports_compact_top_k_one"], true);
        assert_eq!(ready["data"][0]["supports_cognitive_controls"], false);
    }

    #[test]
    fn readiness_reports_explicit_prefill_row_workers() {
        let profile = ModelProfile {
            row_workers: 8,
            ..ModelProfile::default()
        };
        let legacy = profile.readiness(42);
        assert!(legacy["data"][0].get("prefill_row_workers").is_none());

        let ready = profile.readiness_with_prefill_row_workers(42, 16);
        assert_eq!(ready["data"][0]["row_workers"], 8);
        assert_eq!(ready["data"][0]["prefill_row_workers"], 16);
    }
}
