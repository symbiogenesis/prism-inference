//! Composite NPU + GPU projection executor and hybrid prefill coordinator.

use std::time::{Duration as PrefillDuration, Instant};

use bonsai_native_hash::Hasher;
use bonsai_prism_runtime::{
    kernels::{Pq2ProjectionExecutor, PrefillTileEvent, Q8Block},
    model::{Tensor, TensorBytes},
};
use bonsai_ternary::Q8KBlock;

use crate::{
    HeterogeneousPlacementPlan, HybridPrefillSchedule, HybridPrefillStep, OverlapAdmission,
    OverlapStatus, OverlappedPrefill, PrefillStageOutcome, PrefillStageTicket, Result, invalid,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RouteTarget {
    Npu,
    Gpu,
}

/// Telemetry counters and latched fault state for [`CompositeProjectionExecutor`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CompositeTelemetry {
    /// Completed projections routed to the Hexagon NPU child executor.
    pub npu_projections: u64,
    /// Completed projections routed to the Adreno GPU child executor.
    pub gpu_projections: u64,
    /// Whether either child executor has faulted; latches `true` with no CPU fallback.
    pub faulted: bool,
}

const fn valid_component_identity(identity: &str) -> bool {
    !identity.is_empty() && identity.len() <= 256 && identity.is_ascii()
}

fn layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (digits, _) = rest.split_once('.')?;
    if digits.is_empty()
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
        || (digits.len() > 1 && digits.starts_with('0'))
    {
        return None;
    }
    digits.parse::<usize>().ok()
}

struct CompositeCore {
    plan_npu_layers: usize,
    plan_total_layers: usize,
    identity: String,
    telemetry: CompositeTelemetry,
}

impl CompositeCore {
    fn new(
        plan: &HeterogeneousPlacementPlan,
        npu_identity: &str,
        gpu_identity: &str,
    ) -> Result<Self> {
        if plan.cpu_layers != 0
            || plan.total_layers == 0
            || plan.npu_layers + plan.gpu_layers != plan.total_layers
            || plan.layers.len() != plan.total_layers
            || !valid_component_identity(&plan.identity)
            || !valid_component_identity(npu_identity)
            || !valid_component_identity(gpu_identity)
        {
            return Err(invalid("invalid composite projection placement"));
        }
        let mut digest = Hasher::new()?;
        digest.update(b"prism-composite-projection-v1\0")?;
        digest.update(&u64::try_from(plan.npu_layers)?.to_le_bytes())?;
        digest.update(&u64::try_from(plan.total_layers)?.to_le_bytes())?;
        for component in [plan.identity.as_str(), npu_identity, gpu_identity] {
            digest.update(&u64::try_from(component.len())?.to_le_bytes())?;
            digest.update(component.as_bytes())?;
        }
        let identity = crate::finish_sha256_prefixed_hex(digest, "composite-projection-v1:")?;
        Ok(Self {
            plan_npu_layers: plan.npu_layers,
            plan_total_layers: plan.total_layers,
            identity,
            telemetry: CompositeTelemetry::default(),
        })
    }

    fn route(&self, name: &str) -> Option<RouteTarget> {
        let layer = layer_index(name)?;
        if layer < self.plan_npu_layers {
            Some(RouteTarget::Npu)
        } else if layer < self.plan_total_layers {
            Some(RouteTarget::Gpu)
        } else {
            None
        }
    }

    fn group_target(&self, tensors: &[&Tensor]) -> Option<RouteTarget> {
        if self.telemetry.faulted {
            return None;
        }
        let first = tensors.first()?;
        let target = self.route(&first.name)?;
        if tensors
            .iter()
            .skip(1)
            .all(|tensor| self.route(&tensor.name) == Some(target))
        {
            Some(target)
        } else {
            None
        }
    }

    fn single_target(&self, name: &str) -> Option<RouteTarget> {
        if self.telemetry.faulted {
            return None;
        }
        self.route(name)
    }

    const fn record_success(&mut self, target: RouteTarget, count: u64) {
        match target {
            RouteTarget::Npu => self.telemetry.npu_projections += count,
            RouteTarget::Gpu => self.telemetry.gpu_projections += count,
        }
    }

    fn finish_dispatch<T>(
        &mut self,
        target: RouteTarget,
        count: u64,
        result: Result<T>,
    ) -> Result<T> {
        match result {
            Ok(value) => {
                self.record_success(target, count);
                Ok(value)
            }
            Err(error) => {
                self.telemetry.faulted = true;
                Err(error)
            }
        }
    }
}

fn clear_vec_slice(outputs: &mut [Vec<f32>]) {
    for output in outputs.iter_mut() {
        output.clear();
    }
}

/// Strict two-processor [`Pq2ProjectionExecutor`] dispatching prefix layers to a borrowed
/// NPU executor and overflow layers to a borrowed GPU executor according to a
/// [`HeterogeneousPlacementPlan`].
pub type CompositeProjectionExecutor<'a> = OwnedCompositeProjectionExecutor<
    &'a mut dyn Pq2ProjectionExecutor,
    &'a mut dyn Pq2ProjectionExecutor,
>;

/// Owned strict two-processor [`Pq2ProjectionExecutor`] dispatching prefix layers
/// to an owned NPU executor and overflow layers to an owned GPU executor.
pub struct OwnedCompositeProjectionExecutor<N, G> {
    core: CompositeCore,
    npu: N,
    gpu: G,
    serial_prefill: Option<SerialPrefill>,
    overlapped_prefill: Option<OverlappedPrefill>,
    last_overlap_generation: u64,
}

impl<N: Pq2ProjectionExecutor, G: Pq2ProjectionExecutor> OwnedCompositeProjectionExecutor<N, G> {
    /// Construct an owned composite NPU + GPU executor from an explicit placement plan.
    ///
    /// # Errors
    /// Rejects plans with non-zero CPU layers, empty/inconsistent layer tables, or
    /// invalid child executor identities.
    pub fn new(plan: &HeterogeneousPlacementPlan, npu: N, gpu: G) -> Result<Self> {
        let core = CompositeCore::new(plan, npu.identity(), gpu.identity())?;
        Ok(Self {
            core,
            npu,
            gpu,
            serial_prefill: None,
            overlapped_prefill: None,
            last_overlap_generation: 0,
        })
    }

    /// Select synchronous NPU-prefix and Adreno-suffix prompt tiles.
    ///
    /// This serial control uses the child executors' existing projection calls
    /// and graph-owned activations. It does not allocate another activation bank
    /// or select asynchronous device work.
    ///
    /// # Errors
    /// Rejects invalid tile geometry, another selected schedule or an unavailable
    /// suffix tile executor.
    pub fn enable_serial_prefill(&mut self, tile_tokens: usize) -> Result<()> {
        if self.serial_prefill.is_some() || !self.gpu.supports_tile_tokens() {
            return Err(invalid("unavailable composite serial prefill"));
        }
        let schedule = crate::plan_hybrid_prefill_pipeline(
            self.core.plan_total_layers,
            self.core.plan_npu_layers,
            tile_tokens,
            tile_tokens,
        )?;
        let mut digest = Hasher::new()?;
        digest.update(b"prism-composite-serial-prefill-v1\0")?;
        digest.update(self.core.identity.as_bytes())?;
        digest.update(&u64::try_from(tile_tokens)?.to_le_bytes())?;
        self.core.identity = crate::finish_sha256_prefixed_hex(digest, "composite-projection-v1:")?;
        self.serial_prefill = Some(SerialPrefill {
            coordinator: HybridPrefillCoordinator::new(schedule),
            generation: 0,
            request: None,
        });
        Ok(())
    }

    /// Begin a source-selected serial prompt request, if enabled.
    ///
    /// # Errors
    /// Rejects concurrent requests, a faulted executor and exhausted identities.
    pub fn begin_prefill_request(&mut self) -> Result<()> {
        if self.overlapped_prefill.is_some() {
            return Err(invalid("overlapped prefill active"));
        }
        if let Some(prefill) = self.serial_prefill.as_mut() {
            if self.core.telemetry.faulted || prefill.request.is_some() {
                return Err(invalid("serial prefill request unavailable"));
            }
            prefill.generation = prefill
                .generation
                .checked_add(1)
                .ok_or_else(|| invalid("serial prefill generation exhausted"))?;
            prefill.request = Some(PrefillRequest {
                telemetry: SerialPrefillTelemetry {
                    generation: prefill.generation,
                    ..SerialPrefillTelemetry::default()
                },
                ..PrefillRequest::default()
            });
        }
        Ok(())
    }

    /// Finish a source-selected serial prompt request and take its work counts.
    #[must_use]
    pub fn finish_prefill_request(&mut self) -> Option<SerialPrefillTelemetry> {
        let mut request = self.serial_prefill.as_mut()?.request.take()?;
        request.abort_tile();
        Some(request.telemetry)
    }

    /// Whether a selected serial prefill executor requires terminal teardown.
    #[must_use]
    pub const fn serial_prefill_requires_teardown(&self) -> bool {
        self.serial_prefill.is_some() && self.core.telemetry.faulted
    }

    /// Begin a generation-bound two-bank overlapped prefill coordination session.
    ///
    /// Enforces strictly monotonic non-zero generations, exact layer placement
    /// match (`total_layers` and `npu_layers`), and non-faulted composite state.
    ///
    /// # Errors
    /// Rejects faulted executors, concurrent prefill sessions, mismatched layer
    /// placement, reused/zero generations, or invalid bank admission bounds.
    pub fn begin_overlapped_prefill(&mut self, admission: OverlapAdmission) -> Result<()> {
        if self.core.telemetry.faulted {
            return Err(invalid("composite executor faulted"));
        }
        if self.overlapped_prefill.is_some()
            || self
                .serial_prefill
                .as_ref()
                .is_some_and(|prefill| prefill.request.is_some())
        {
            return Err(invalid("composite prefill request already active"));
        }
        if admission.total_layers != self.core.plan_total_layers
            || admission.npu_layers != self.core.plan_npu_layers
        {
            return Err(invalid("overlap admission layer placement mismatch"));
        }
        if admission.generation <= self.last_overlap_generation {
            return Err(invalid("overlap generation must strictly advance"));
        }
        let overlap = OverlappedPrefill::new(admission)?;
        self.last_overlap_generation = admission.generation;
        self.overlapped_prefill = Some(overlap);
        Ok(())
    }

    /// Issue the next causal wave of two-bank prefill leases (`[Prefix, Suffix]`).
    ///
    /// Adjacent microbatches alternate between banks `0` and `1` so concurrent
    /// prefix and suffix stages never alias.
    ///
    /// # Errors
    /// Rejects faulted executors, missing sessions, or waves admitted before both
    /// current stages reach terminal settlement.
    pub fn admit_overlap_wave(&mut self) -> Result<[Option<PrefillStageTicket>; 2]> {
        if self.core.telemetry.faulted {
            return Err(invalid("composite executor faulted"));
        }
        let overlap = self
            .overlapped_prefill
            .as_mut()
            .ok_or_else(|| invalid("no active overlapped prefill"))?;
        overlap.admit_step()
    }

    /// Record one verified terminal stage outcome for an active overlap ticket.
    ///
    /// Remains permitted during drain after cancellation or failure so all
    /// outstanding bank leases settle before rollback or teardown.
    ///
    /// # Errors
    /// Rejects missing sessions, stale/unknown tickets, or contradictory work
    /// counts (which release that lease and latch composite failure).
    pub fn record_overlap_terminal(
        &mut self,
        ticket: PrefillStageTicket,
        outcome: PrefillStageOutcome,
    ) -> Result<()> {
        let overlap = self
            .overlapped_prefill
            .as_mut()
            .ok_or_else(|| invalid("no active overlapped prefill"))?;
        let result = overlap.record_terminal(ticket, outcome);
        if overlap.has_terminal_failure() {
            self.core.telemetry.faulted = true;
        }
        result
    }

    /// Stop admitting new overlap waves while preserving pending leases for drain.
    ///
    /// # Errors
    /// Rejects missing sessions or sessions that already reached completion.
    pub fn cancel_overlapped_prefill(&mut self) -> Result<OverlapStatus> {
        let overlap = self
            .overlapped_prefill
            .as_mut()
            .ok_or_else(|| invalid("no active overlapped prefill"))?;
        if overlap.status() == OverlapStatus::Complete {
            return Err(invalid("cannot cancel completed overlapped prefill"));
        }
        overlap.cancel();
        Ok(overlap.status())
    }

    /// Retire a terminally settled overlapped prefill session (`Complete`,
    /// `Cancelled`, or `Failed`) after all outstanding bank leases have drained.
    ///
    /// # Errors
    /// Rejects missing sessions or sessions still in `Running` or `Draining`.
    pub fn finish_overlapped_prefill(&mut self) -> Result<OverlapStatus> {
        let overlap = self
            .overlapped_prefill
            .as_ref()
            .ok_or_else(|| invalid("no active overlapped prefill"))?;
        let status = overlap.status();
        match status {
            OverlapStatus::Running | OverlapStatus::Draining => {
                return Err(invalid(
                    "overlapped prefill has not reached terminal settlement",
                ));
            }
            OverlapStatus::Complete | OverlapStatus::Cancelled | OverlapStatus::Failed => {}
        }
        self.overlapped_prefill = None;
        Ok(status)
    }

    /// Current status of the active overlapped prefill session, if any.
    #[must_use]
    pub fn overlapped_prefill_status(&self) -> Option<OverlapStatus> {
        self.overlapped_prefill
            .as_ref()
            .map(OverlappedPrefill::status)
    }

    /// Completed logical microbatches per stage for the active overlapped prefill session.
    #[must_use]
    pub fn overlapped_prefill_completed_stages(&self) -> Option<[usize; 2]> {
        self.overlapped_prefill
            .as_ref()
            .map(OverlappedPrefill::completed_stages)
    }

    /// Snapshot cumulative NPU/GPU projection counts and latched fault status.
    #[must_use]
    pub const fn telemetry(&self) -> CompositeTelemetry {
        self.core.telemetry
    }
}

fn supports_native_q2_multi_lora<S: hexagon_native_rpc::NativeQ2Submitter>(
    core: &CompositeCore,
    npu: &crate::NativeQ2Executor<S>,
    tensors: [&Tensor; 3],
    max_rank: usize,
) -> bool {
    core.group_target(&tensors) == Some(RouteTarget::Npu)
        && npu.supports_f32_ffn_chain_multi_lora(tensors, max_rank)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep composite FFN chain inputs, multi-rank LoRA A rows, dot outputs and chain output together"
)]
fn dispatch_native_q2_multi_lora<S: hexagon_native_rpc::NativeQ2Submitter>(
    core: &mut CompositeCore,
    npu: &mut crate::NativeQ2Executor<S>,
    tensors: [&Tensor; 3],
    activation: &[f32],
    residual: Option<&[f32]>,
    hadamard_block_size: Option<u32>,
    lora_a_rows: &[&[f32]],
    lora_dots: &mut Vec<f32>,
    output: &mut Vec<f32>,
) -> Result<()> {
    lora_dots.clear();
    output.clear();
    let target = core
        .group_target(&tensors)
        .filter(|&target| {
            target == RouteTarget::Npu
                && npu.supports_f32_ffn_chain_multi_lora(tensors, lora_a_rows.len())
        })
        .ok_or_else(|| invalid("unavailable composite F32 FFN chain multi-rank LoRA placement"))?;
    let result = npu.project_f32_ffn_chain_multi_lora(
        tensors,
        activation,
        residual,
        hadamard_block_size,
        lora_a_rows,
        lora_dots,
        output,
    );
    if result.is_err() {
        lora_dots.clear();
        output.clear();
    }
    core.finish_dispatch(target, 3, result)
}

impl<S: hexagon_native_rpc::NativeQ2Submitter, G: Pq2ProjectionExecutor>
    OwnedCompositeProjectionExecutor<crate::NativeQ2Executor<S>, G>
{
    /// Whether a full intra-layer FFN chain with an inline `F32` `ffn_down`
    /// multi-rank `LoRA` A dot side-branch (`1..=16`) is supported on the NPU prefix.
    #[must_use]
    pub fn supports_f32_ffn_chain_multi_lora(
        &self,
        tensors: [&Tensor; 3],
        max_rank: usize,
    ) -> bool {
        supports_native_q2_multi_lora(&self.core, &self.npu, tensors, max_rank)
    }

    /// Execute a full intra-layer FFN chain with an inline `F32` `ffn_down`
    /// multi-rank `LoRA` A dot side-branch (`1..=16`) on the NPU prefix, writing
    /// all `R` finite dot products to `lora_dots` alongside `output`.
    ///
    /// # Errors
    /// Rejects unavailable placement, unsupported ranks, nonfinite inputs/outputs
    /// or child execution failures, latching composite fault status on failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep composite FFN chain inputs, multi-rank LoRA A rows, dot outputs and chain output together"
    )]
    pub fn project_f32_ffn_chain_multi_lora(
        &mut self,
        tensors: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a_rows: &[&[f32]],
        lora_dots: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        dispatch_native_q2_multi_lora(
            &mut self.core,
            &mut self.npu,
            tensors,
            activation,
            residual,
            hadamard_block_size,
            lora_a_rows,
            lora_dots,
            output,
        )
    }
}

impl<S: hexagon_native_rpc::NativeQ2Submitter, G: Pq2ProjectionExecutor>
    OwnedCompositeProjectionExecutor<&mut crate::NativeQ2Executor<S>, G>
{
    /// Whether a full intra-layer FFN chain with an inline `F32` `ffn_down`
    /// multi-rank `LoRA` A dot side-branch (`1..=16`) is supported on the NPU prefix.
    #[must_use]
    pub fn supports_f32_ffn_chain_multi_lora(
        &self,
        tensors: [&Tensor; 3],
        max_rank: usize,
    ) -> bool {
        supports_native_q2_multi_lora(&self.core, self.npu, tensors, max_rank)
    }

    /// Execute a full intra-layer FFN chain with an inline `F32` `ffn_down`
    /// multi-rank `LoRA` A dot side-branch (`1..=16`) on the NPU prefix, writing
    /// all `R` finite dot products to `lora_dots` alongside `output`.
    ///
    /// # Errors
    /// Rejects unavailable placement, unsupported ranks, nonfinite inputs/outputs
    /// or child execution failures, latching composite fault status on failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep composite FFN chain inputs, multi-rank LoRA A rows, dot outputs and chain output together"
    )]
    pub fn project_f32_ffn_chain_multi_lora(
        &mut self,
        tensors: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a_rows: &[&[f32]],
        lora_dots: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        dispatch_native_q2_multi_lora(
            &mut self.core,
            self.npu,
            tensors,
            activation,
            residual,
            hadamard_block_size,
            lora_a_rows,
            lora_dots,
            output,
        )
    }
}

impl<'a>
    OwnedCompositeProjectionExecutor<
        &'a mut dyn Pq2ProjectionExecutor,
        &'a mut dyn Pq2ProjectionExecutor,
    >
{
    /// Whether a rank-one `LoRA` A FFN chain side-branch is supported through
    /// the trait-object composite wrapper (`max_rank == 1`).
    #[must_use]
    pub fn supports_f32_ffn_chain_multi_lora(
        &self,
        tensors: [&Tensor; 3],
        max_rank: usize,
    ) -> bool {
        max_rank == 1 && self.supports_f32_ffn_chain_lora(tensors)
    }

    /// Execute a rank-one `LoRA` A FFN chain side-branch through the trait-object
    /// composite wrapper (`lora_a_rows.len() == 1`).
    ///
    /// # Errors
    /// Rejects `lora_a_rows.len() != 1`, unavailable placement, nonfinite outputs,
    /// or child execution failures, latching composite fault status on failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep composite FFN chain inputs, multi-rank LoRA A rows, dot outputs and chain output together"
    )]
    pub fn project_f32_ffn_chain_multi_lora(
        &mut self,
        tensors: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a_rows: &[&[f32]],
        lora_dots: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        lora_dots.clear();
        output.clear();
        let [lora_a] = lora_a_rows else {
            return Err(invalid(
                "composite trait-object executor supports only rank-1 multi-LoRA fallback",
            ));
        };
        lora_dots
            .try_reserve_exact(1)
            .map_err(|_| invalid("composite LoRA dot allocation failed"))?;
        let dot = self.project_f32_ffn_chain_lora(
            tensors,
            activation,
            residual,
            hadamard_block_size,
            lora_a,
            true,
            output,
        )?;
        if !dot.is_finite() {
            self.core.telemetry.faulted = true;
            lora_dots.clear();
            output.clear();
            return Err(invalid("nonfinite composite LoRA dot"));
        }
        lora_dots.push(dot);
        Ok(())
    }
}

impl<N: Pq2ProjectionExecutor, G: Pq2ProjectionExecutor> Pq2ProjectionExecutor
    for OwnedCompositeProjectionExecutor<N, G>
{
    fn identity(&self) -> &str {
        &self.core.identity
    }

    fn operation_capacity(&self) -> Option<u64> {
        if self.core.telemetry.faulted {
            Some(0)
        } else {
            self.npu
                .operation_capacity()
                .zip(self.gpu.operation_capacity())
                .and_then(|(left, right)| left.checked_add(right))
        }
    }

    fn operation_count(&self, tensor: &Tensor) -> Option<u64> {
        match self.core.single_target(&tensor.name)? {
            RouteTarget::Npu => self.npu.operation_count(tensor),
            RouteTarget::Gpu => self.gpu.operation_count(tensor),
        }
    }

    fn supports(&self, tensor: &Tensor) -> bool {
        match self.core.single_target(&tensor.name) {
            Some(RouteTarget::Npu) => self.npu.supports(tensor),
            Some(RouteTarget::Gpu) => self.gpu.supports(tensor),
            None => false,
        }
    }

    fn supports_q8(&self, tensor: &Tensor) -> bool {
        match self.core.single_target(&tensor.name) {
            Some(RouteTarget::Npu) => self.npu.supports_q8(tensor),
            Some(RouteTarget::Gpu) => self.gpu.supports_q8(tensor),
            None => false,
        }
    }

    fn supports_f32(&self, tensor: &Tensor) -> bool {
        match self.core.single_target(&tensor.name) {
            Some(RouteTarget::Npu) => self.npu.supports_f32(tensor),
            Some(RouteTarget::Gpu) => self.gpu.supports_f32(tensor),
            None => false,
        }
    }

    fn supports_f32_group(&self, tensors: &[&Tensor]) -> bool {
        match self.core.group_target(tensors) {
            Some(RouteTarget::Npu) => self.npu.supports_f32_group(tensors),
            Some(RouteTarget::Gpu) => self.gpu.supports_f32_group(tensors),
            None => false,
        }
    }

    fn project(
        &mut self,
        tensor: &Tensor,
        activation: &[Q8KBlock],
        fused: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        output.clear();
        let target = self
            .core
            .single_target(&tensor.name)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports(tensor),
                RouteTarget::Gpu => self.gpu.supports(tensor),
            })
            .ok_or_else(|| invalid("unavailable composite Q8_K projection placement"))?;
        let result = match target {
            RouteTarget::Npu => self.npu.project(tensor, activation, fused, output),
            RouteTarget::Gpu => self.gpu.project(tensor, activation, fused, output),
        };
        if result.is_err() {
            output.clear();
        }
        self.core.finish_dispatch(target, 1, result)
    }

    fn project_q8(
        &mut self,
        tensor: &Tensor,
        activation: &[Q8Block],
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        output.clear();
        let target = self
            .core
            .single_target(&tensor.name)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_q8(tensor),
                RouteTarget::Gpu => self.gpu.supports_q8(tensor),
            })
            .ok_or_else(|| invalid("unavailable composite Q8_0 projection placement"))?;
        let result = match target {
            RouteTarget::Npu => self.npu.project_q8(tensor, activation, pinned, output),
            RouteTarget::Gpu => self.gpu.project_q8(tensor, activation, pinned, output),
        };
        if result.is_err() {
            output.clear();
        }
        self.core.finish_dispatch(target, 1, result)
    }

    fn project_f32(
        &mut self,
        tensor: &Tensor,
        activation: &[f32],
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        output.clear();
        let target = self
            .core
            .single_target(&tensor.name)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32(tensor),
                RouteTarget::Gpu => self.gpu.supports_f32(tensor),
            })
            .ok_or_else(|| invalid("unavailable composite F32 projection placement"))?;
        let result = match target {
            RouteTarget::Npu => self.npu.project_f32(tensor, activation, pinned, output),
            RouteTarget::Gpu => self.gpu.project_f32(tensor, activation, pinned, output),
        };
        if result.is_err() {
            output.clear();
        }
        self.core.finish_dispatch(target, 1, result)
    }

    fn project_f32_group(
        &mut self,
        tensors: &[&Tensor],
        activation: &[f32],
        pinned: bool,
        outputs: &mut [&mut Vec<f32>],
    ) -> Result<()> {
        for output in outputs.iter_mut() {
            output.clear();
        }
        let target = self
            .core
            .group_target(tensors)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_group(tensors),
                RouteTarget::Gpu => self.gpu.supports_f32_group(tensors),
            })
            .ok_or_else(|| invalid("unavailable composite F32 group projection placement"))?;
        let count = u64::try_from(tensors.len())?;
        let result = match target {
            RouteTarget::Npu => self
                .npu
                .project_f32_group(tensors, activation, pinned, outputs),
            RouteTarget::Gpu => self
                .gpu
                .project_f32_group(tensors, activation, pinned, outputs),
        };
        if result.is_err() {
            for output in outputs.iter_mut() {
                output.clear();
            }
        }
        self.core.finish_dispatch(target, count, result)
    }

    fn project_f32_tokens(
        &mut self,
        tensor: &Tensor,
        activations: &[Vec<f32>],
        pinned: bool,
        outputs: &mut [Vec<f32>],
    ) -> Result<()> {
        clear_vec_slice(outputs);
        if activations.len() != outputs.len() {
            return Err(invalid("mismatched F32 token projection outputs"));
        }
        let target = self
            .core
            .single_target(&tensor.name)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32(tensor),
                RouteTarget::Gpu => self.gpu.supports_f32(tensor),
            })
            .ok_or_else(|| invalid("unavailable composite F32 token projection placement"))?;
        let count = u64::try_from(activations.len())?;
        let result = match target {
            RouteTarget::Npu => self
                .npu
                .project_f32_tokens(tensor, activations, pinned, outputs),
            RouteTarget::Gpu => self
                .gpu
                .project_f32_tokens(tensor, activations, pinned, outputs),
        };
        if result.is_err() {
            clear_vec_slice(outputs);
        }
        self.core.finish_dispatch(target, count, result)
    }

    fn project_f32_pair_tokens(
        &mut self,
        tensors: [&Tensor; 2],
        activations: &[Vec<f32>],
        pinned: bool,
        outputs_a: &mut [Vec<f32>],
        outputs_b: &mut [Vec<f32>],
    ) -> Result<()> {
        clear_vec_slice(outputs_a);
        clear_vec_slice(outputs_b);
        if activations.len() != outputs_a.len() || activations.len() != outputs_b.len() {
            return Err(invalid("mismatched F32 pair token projection outputs"));
        }
        let target = self
            .core
            .group_target(&tensors)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_group(&tensors),
                RouteTarget::Gpu => self.gpu.supports_f32_group(&tensors),
            })
            .ok_or_else(|| invalid("unavailable composite F32 pair token projection placement"))?;
        let count = u64::try_from(activations.len().saturating_mul(2))?;
        let result = match target {
            RouteTarget::Npu => {
                self.npu
                    .project_f32_pair_tokens(tensors, activations, pinned, outputs_a, outputs_b)
            }
            RouteTarget::Gpu => {
                self.gpu
                    .project_f32_pair_tokens(tensors, activations, pinned, outputs_a, outputs_b)
            }
        };
        if result.is_err() {
            clear_vec_slice(outputs_a);
            clear_vec_slice(outputs_b);
        }
        self.core.finish_dispatch(target, count, result)
    }

    fn project_f32_triple_tokens(
        &mut self,
        tensors: [&Tensor; 3],
        activations: &[Vec<f32>],
        pinned: bool,
        outputs_a: &mut [Vec<f32>],
        outputs_b: &mut [Vec<f32>],
        outputs_c: &mut [Vec<f32>],
    ) -> Result<()> {
        clear_vec_slice(outputs_a);
        clear_vec_slice(outputs_b);
        clear_vec_slice(outputs_c);
        if activations.len() != outputs_a.len()
            || activations.len() != outputs_b.len()
            || activations.len() != outputs_c.len()
        {
            return Err(invalid("mismatched F32 triple token projection outputs"));
        }
        let target = self
            .core
            .group_target(&tensors)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_group(&tensors),
                RouteTarget::Gpu => self.gpu.supports_f32_group(&tensors),
            })
            .ok_or_else(|| {
                invalid("unavailable composite F32 triple token projection placement")
            })?;
        let count = u64::try_from(activations.len().saturating_mul(3))?;
        let result = match target {
            RouteTarget::Npu => self.npu.project_f32_triple_tokens(
                tensors,
                activations,
                pinned,
                outputs_a,
                outputs_b,
                outputs_c,
            ),
            RouteTarget::Gpu => self.gpu.project_f32_triple_tokens(
                tensors,
                activations,
                pinned,
                outputs_a,
                outputs_b,
                outputs_c,
            ),
        };
        if result.is_err() {
            clear_vec_slice(outputs_a);
            clear_vec_slice(outputs_b);
            clear_vec_slice(outputs_c);
        }
        self.core.finish_dispatch(target, count, result)
    }

    fn supports_f32_ffn_swiglu(&self, gate: &Tensor, up: &Tensor) -> bool {
        match self.core.group_target(&[gate, up]) {
            Some(RouteTarget::Npu) => self.npu.supports_f32_ffn_swiglu(gate, up),
            Some(RouteTarget::Gpu) => self.gpu.supports_f32_ffn_swiglu(gate, up),
            None => false,
        }
    }

    fn project_f32_ffn_swiglu(
        &mut self,
        gate: &Tensor,
        up: &Tensor,
        activation: &[f32],
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        output.clear();
        let target = self
            .core
            .group_target(&[gate, up])
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_ffn_swiglu(gate, up),
                RouteTarget::Gpu => self.gpu.supports_f32_ffn_swiglu(gate, up),
            })
            .ok_or_else(|| invalid("unavailable composite F32 FFN SwiGLU placement"))?;
        let result = match target {
            RouteTarget::Npu => self
                .npu
                .project_f32_ffn_swiglu(gate, up, activation, pinned, output),
            RouteTarget::Gpu => self
                .gpu
                .project_f32_ffn_swiglu(gate, up, activation, pinned, output),
        };
        if result.is_err() {
            output.clear();
        }
        self.core.finish_dispatch(target, 2, result)
    }

    fn project_f32_ffn_swiglu_tokens(
        &mut self,
        gate: &Tensor,
        up: &Tensor,
        activations: &[Vec<f32>],
        pinned: bool,
        outputs: &mut [Vec<f32>],
    ) -> Result<()> {
        clear_vec_slice(outputs);
        if activations.len() != outputs.len() {
            return Err(invalid(
                "mismatched F32 FFN SwiGLU token projection outputs",
            ));
        }
        let target = self
            .core
            .group_target(&[gate, up])
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_ffn_swiglu(gate, up),
                RouteTarget::Gpu => self.gpu.supports_f32_ffn_swiglu(gate, up),
            })
            .ok_or_else(|| invalid("unavailable composite F32 FFN SwiGLU token placement"))?;
        let count = u64::try_from(activations.len().saturating_mul(2))?;
        let result = match target {
            RouteTarget::Npu => {
                self.npu
                    .project_f32_ffn_swiglu_tokens(gate, up, activations, pinned, outputs)
            }
            RouteTarget::Gpu => {
                self.gpu
                    .project_f32_ffn_swiglu_tokens(gate, up, activations, pinned, outputs)
            }
        };
        if result.is_err() {
            clear_vec_slice(outputs);
        }
        self.core.finish_dispatch(target, count, result)
    }

    fn supports_f32_ffn_chain(&self, tensors: [&Tensor; 3]) -> bool {
        match self.core.group_target(&tensors) {
            Some(RouteTarget::Npu) => self.npu.supports_f32_ffn_chain(tensors),
            Some(RouteTarget::Gpu) => self.gpu.supports_f32_ffn_chain(tensors),
            None => false,
        }
    }

    fn ffn_up_hadamard_signs_for(&self, tensors: [&Tensor; 3]) -> Option<&[f32]> {
        match self.core.group_target(&tensors) {
            Some(RouteTarget::Npu) => self.npu.ffn_up_hadamard_signs_for(tensors),
            Some(RouteTarget::Gpu) => self.gpu.ffn_up_hadamard_signs_for(tensors),
            None => None,
        }
    }

    fn supports_tile_tokens(&self) -> bool {
        if self.serial_prefill.is_some() {
            // A failed serial schedule must refuse its next request before graph
            // work. Advertising CPU fallback here would hide a device fault.
            return true;
        }
        !self.core.telemetry.faulted
            && (self.core.plan_npu_layers == 0 || self.npu.supports_tile_tokens())
            && (self.core.plan_npu_layers == self.core.plan_total_layers
                || self.gpu.supports_tile_tokens())
    }

    fn prefill_handoff_layer(&self) -> Option<usize> {
        self.serial_prefill
            .as_ref()
            .map(|_| self.core.plan_npu_layers)
    }

    fn prefill_tile_event(&mut self, event: PrefillTileEvent) -> Result<()> {
        let Some(prefill) = &mut self.serial_prefill else {
            return Ok(());
        };
        if self.core.telemetry.faulted && event != PrefillTileEvent::Abort {
            return Err(invalid("faulted composite serial prefill"));
        }
        prefill.record(event)
    }

    fn release_host_weight_binding(
        &mut self,
        previous_tensor: &Tensor,
        released_data: &TensorBytes,
    ) -> bool {
        match self.core.single_target(&previous_tensor.name) {
            Some(RouteTarget::Npu) => self
                .npu
                .release_host_weight_binding(previous_tensor, released_data),
            Some(RouteTarget::Gpu) => self
                .gpu
                .release_host_weight_binding(previous_tensor, released_data),
            None => false,
        }
    }

    fn has_released_host_weight(&self, tensor: &Tensor) -> bool {
        match self.core.single_target(&tensor.name) {
            Some(RouteTarget::Npu) => self.npu.has_released_host_weight(tensor),
            Some(RouteTarget::Gpu) => self.gpu.has_released_host_weight(tensor),
            None => false,
        }
    }

    fn project_f32_ffn_chain(
        &mut self,
        tensors: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        output.clear();
        let target = self
            .core
            .group_target(&tensors)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_ffn_chain(tensors),
                RouteTarget::Gpu => self.gpu.supports_f32_ffn_chain(tensors),
            })
            .ok_or_else(|| invalid("unavailable composite F32 FFN chain placement"))?;
        let result = match target {
            RouteTarget::Npu => self.npu.project_f32_ffn_chain(
                tensors,
                activation,
                residual,
                hadamard_block_size,
                pinned,
                output,
            ),
            RouteTarget::Gpu => self.gpu.project_f32_ffn_chain(
                tensors,
                activation,
                residual,
                hadamard_block_size,
                pinned,
                output,
            ),
        };
        if result.is_err() {
            output.clear();
        }
        self.core.finish_dispatch(target, 3, result)
    }

    fn supports_f32_ffn_chain_lora(&self, tensors: [&Tensor; 3]) -> bool {
        match self.core.group_target(&tensors) {
            Some(RouteTarget::Npu) => self.npu.supports_f32_ffn_chain_lora(tensors),
            Some(RouteTarget::Gpu) => self.gpu.supports_f32_ffn_chain_lora(tensors),
            None => false,
        }
    }

    fn project_f32_ffn_chain_lora(
        &mut self,
        tensors: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a: &[f32],
        pinned: bool,
        output: &mut Vec<f32>,
    ) -> Result<f32> {
        output.clear();
        let target = self
            .core
            .group_target(&tensors)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_ffn_chain_lora(tensors),
                RouteTarget::Gpu => self.gpu.supports_f32_ffn_chain_lora(tensors),
            })
            .ok_or_else(|| invalid("unavailable composite F32 FFN chain LoRA placement"))?;
        let result = match target {
            RouteTarget::Npu => self.npu.project_f32_ffn_chain_lora(
                tensors,
                activation,
                residual,
                hadamard_block_size,
                lora_a,
                pinned,
                output,
            ),
            RouteTarget::Gpu => self.gpu.project_f32_ffn_chain_lora(
                tensors,
                activation,
                residual,
                hadamard_block_size,
                lora_a,
                pinned,
                output,
            ),
        };
        if result.is_err() {
            output.clear();
        }
        self.core.finish_dispatch(target, 3, result)
    }

    fn supports_f32_ffn_chain_multi_lora(&self, tensors: [&Tensor; 3], max_rank: usize) -> bool {
        match self.core.group_target(&tensors) {
            Some(RouteTarget::Npu) => self
                .npu
                .supports_f32_ffn_chain_multi_lora(tensors, max_rank),
            Some(RouteTarget::Gpu) => self
                .gpu
                .supports_f32_ffn_chain_multi_lora(tensors, max_rank),
            None => false,
        }
    }

    fn project_f32_ffn_chain_multi_lora(
        &mut self,
        tensors: [&Tensor; 3],
        activation: &[f32],
        residual: Option<&[f32]>,
        hadamard_block_size: Option<u32>,
        lora_a_rows: &[&[f32]],
        pinned: bool,
        lora_dots: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> Result<()> {
        lora_dots.clear();
        output.clear();
        let rank = lora_a_rows.len();
        let target = self
            .core
            .group_target(&tensors)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_ffn_chain_multi_lora(tensors, rank),
                RouteTarget::Gpu => self.gpu.supports_f32_ffn_chain_multi_lora(tensors, rank),
            })
            .ok_or_else(|| {
                invalid("unavailable composite F32 FFN chain multi-rank LoRA placement")
            })?;
        let result = match target {
            RouteTarget::Npu => self.npu.project_f32_ffn_chain_multi_lora(
                tensors,
                activation,
                residual,
                hadamard_block_size,
                lora_a_rows,
                pinned,
                lora_dots,
                output,
            ),
            RouteTarget::Gpu => self.gpu.project_f32_ffn_chain_multi_lora(
                tensors,
                activation,
                residual,
                hadamard_block_size,
                lora_a_rows,
                pinned,
                lora_dots,
                output,
            ),
        };
        if result.is_err() {
            lora_dots.clear();
            output.clear();
        }
        self.core.finish_dispatch(target, 3, result)
    }

    fn project_f32_ffn_chain_tokens(
        &mut self,
        tensors: [&Tensor; 3],
        activations: &[Vec<f32>],
        residuals: Option<&[Vec<f32>]>,
        hadamard_block_size: Option<u32>,
        pinned: bool,
        outputs: &mut [Vec<f32>],
    ) -> Result<()> {
        clear_vec_slice(outputs);
        if activations.len() != outputs.len()
            || residuals.is_some_and(|res| res.len() != activations.len())
        {
            return Err(invalid("mismatched F32 FFN chain token projection outputs"));
        }
        let target = self
            .core
            .group_target(&tensors)
            .filter(|&target| match target {
                RouteTarget::Npu => self.npu.supports_f32_ffn_chain(tensors),
                RouteTarget::Gpu => self.gpu.supports_f32_ffn_chain(tensors),
            })
            .ok_or_else(|| invalid("unavailable composite F32 FFN chain token placement"))?;
        let count = u64::try_from(activations.len().saturating_mul(3))?;
        let result = match target {
            RouteTarget::Npu => self.npu.project_f32_ffn_chain_tokens(
                tensors,
                activations,
                residuals,
                hadamard_block_size,
                pinned,
                outputs,
            ),
            RouteTarget::Gpu => self.gpu.project_f32_ffn_chain_tokens(
                tensors,
                activations,
                residuals,
                hadamard_block_size,
                pinned,
                outputs,
            ),
        };
        if result.is_err() {
            clear_vec_slice(outputs);
        }
        self.core.finish_dispatch(target, count, result)
    }
}

/// Work completed or abandoned by one serial composite prefill request.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SerialPrefillTelemetry {
    /// Monotonic identity of the model worker's request.
    pub generation: u64,
    /// Tiles that reached the checked prefix-to-suffix boundary.
    pub handoffs: usize,
    /// Tile stages and any final head completed before request settlement.
    pub completed_tiles: usize,
    /// Causal tokens covered by completed tiles.
    pub completed_tokens: usize,
    /// Provisional tiles abandoned by cancellation or execution failure.
    pub aborted_tiles: usize,
    /// Host wall time to reach handoff, including CPU work within the prefix.
    pub prefix_elapsed: PrefillDuration,
    /// Host wall time from handoff to tile finish, including any output head.
    pub suffix_elapsed: PrefillDuration,
}

struct SerialPrefill {
    coordinator: HybridPrefillCoordinator,
    generation: u64,
    request: Option<PrefillRequest>,
}

#[derive(Default)]
struct PrefillRequest {
    telemetry: SerialPrefillTelemetry,
    tile: Option<PrefillTile>,
    next_position: Option<usize>,
}

struct PrefillTile {
    start: usize,
    end: usize,
    stage_started: Instant,
}

impl PrefillRequest {
    const fn abort_tile(&mut self) {
        if self.tile.take().is_some() {
            self.telemetry.aborted_tiles += 1;
        }
    }
}

impl SerialPrefill {
    fn record(&mut self, event: PrefillTileEvent) -> Result<()> {
        let request = self
            .request
            .as_mut()
            .ok_or_else(|| invalid("serial prefill requires an active request"))?;
        let coordinator = &mut self.coordinator;
        match event {
            PrefillTileEvent::Begin {
                position,
                tokens,
                layers,
            } => {
                if request.tile.is_some()
                    || request.next_position.is_some_and(|next| position != next)
                    || layers != coordinator.schedule.cpu_layer_range.end
                    || tokens == 0
                    || tokens > coordinator.schedule.microbatch_tokens
                {
                    return Err(invalid("invalid or noncontiguous serial prefill tile"));
                }
                let end = position
                    .checked_add(tokens)
                    .ok_or_else(|| invalid("serial prefill token range overflow"))?;
                coordinator.completed = 0;
                coordinator.npu_steps = 0;
                coordinator.gpu_steps = 0;
                request.tile = Some(PrefillTile {
                    start: position,
                    end,
                    stage_started: Instant::now(),
                });
            }
            PrefillTileEvent::Handoff => {
                let tile = request
                    .tile
                    .as_mut()
                    .ok_or_else(|| invalid("serial prefill handoff without tile"))?;
                coordinator.record_next_step(0)?;
                let now = Instant::now();
                request.telemetry.prefix_elapsed += now.duration_since(tile.stage_started);
                request.telemetry.handoffs += 1;
                tile.stage_started = now;
            }
            PrefillTileEvent::Finish => {
                let tile = request
                    .tile
                    .as_ref()
                    .ok_or_else(|| invalid("serial prefill finish without tile"))?;
                coordinator.record_next_step(1)?;
                request.telemetry.suffix_elapsed += tile.stage_started.elapsed();
                request.telemetry.completed_tiles += 1;
                request.telemetry.completed_tokens += tile.end - tile.start;
                request.next_position = Some(tile.end);
                request.tile = None;
            }
            PrefillTileEvent::Abort => request.abort_tile(),
        }
        Ok(())
    }
}

/// Ordered state tracker advancing through a [`HybridPrefillSchedule`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridPrefillCoordinator {
    schedule: HybridPrefillSchedule,
    completed: usize,
    npu_steps: usize,
    gpu_steps: usize,
}

impl HybridPrefillCoordinator {
    /// Start coordinating the supplied double-buffered NPU + secondary prefill schedule.
    #[must_use]
    pub const fn new(schedule: HybridPrefillSchedule) -> Self {
        Self {
            schedule,
            completed: 0,
            npu_steps: 0,
            gpu_steps: 0,
        }
    }

    /// Build a coordinator using `WarmupUbatchFallback` to halve the prefill micro-batch
    /// if initial NPU warmup/mapping rejects larger micro-batches (`qualcomm/GenieX` PR `#1702`).
    ///
    /// # Errors
    /// Propagates schedule errors or the final warmup error when `min_ubatch` also fails.
    pub fn with_warmup_fallback<F>(
        total_layers: usize,
        npu_layers: usize,
        prompt_tokens: usize,
        fallback: crate::WarmupUbatchFallback,
        mut try_warmup: F,
    ) -> Result<(Self, crate::WarmupFallbackReport)>
    where
        F: FnMut(&HybridPrefillSchedule) -> Result<()>,
    {
        crate::run_with_ubatch_fallback(fallback, |ubatch| {
            let schedule = crate::plan_hybrid_prefill_pipeline(
                total_layers,
                npu_layers,
                prompt_tokens,
                ubatch,
            )?;
            try_warmup(&schedule)?;
            Ok(Self::new(schedule))
        })
    }

    /// Number of schedule steps completed so far.
    #[must_use]
    pub const fn completed_steps(&self) -> usize {
        self.completed
    }

    /// Completed microbatch invocations on Stage 0 (Hexagon NPU).
    #[must_use]
    pub const fn npu_steps_completed(&self) -> usize {
        self.npu_steps
    }

    /// Completed microbatch invocations on Stage 1 (Adreno GPU / Oryon CPU overflow).
    #[must_use]
    pub const fn gpu_steps_completed(&self) -> usize {
        self.gpu_steps
    }

    /// Whether every step in the schedule has completed.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.completed == self.schedule.steps.len()
    }

    /// Advance the pipeline by one verified step index without skipping or replaying steps.
    ///
    /// # Errors
    /// Rejects out-of-order indices and calls after the final scheduled step.
    pub fn record_next_step(&mut self, expected_step_index: usize) -> Result<HybridPrefillStep> {
        if expected_step_index != self.completed || self.completed >= self.schedule.steps.len() {
            return Err(invalid("out-of-order hybrid prefill step"));
        }
        let step = self.schedule.steps[self.completed].clone();
        if step.npu_microbatch.is_some() {
            self.npu_steps += 1;
        }
        if step.cpu_microbatch.is_some() {
            self.gpu_steps += 1;
        }
        self.completed += 1;
        Ok(step)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        AcceleratorTarget, plan_hybrid_prefill_pipeline, plan_x1_v73_three_processor_placement,
    };

    struct MockExecutor {
        id: &'static str,
        capacity: Option<u64>,
        fail_on: Option<&'static str>,
        tile_tokens: bool,
        calls: usize,
    }

    impl MockExecutor {
        fn check_fail(&self, tensors: &[&Tensor], message: &str) -> Result<()> {
            if tensors
                .iter()
                .any(|tensor| self.fail_on == Some(tensor.name.as_str()))
            {
                return Err(invalid(message));
            }
            Ok(())
        }
    }

    impl Pq2ProjectionExecutor for MockExecutor {
        fn identity(&self) -> &str {
            self.id
        }

        fn operation_capacity(&self) -> Option<u64> {
            self.capacity
        }

        fn operation_count(&self, _tensor: &Tensor) -> Option<u64> {
            Some(1)
        }

        fn supports(&self, _tensor: &Tensor) -> bool {
            true
        }

        fn supports_q8(&self, _tensor: &Tensor) -> bool {
            true
        }

        fn supports_f32(&self, _tensor: &Tensor) -> bool {
            true
        }

        fn supports_f32_group(&self, tensors: &[&Tensor]) -> bool {
            !tensors.is_empty()
        }

        fn supports_tile_tokens(&self) -> bool {
            self.tile_tokens
        }

        fn project(
            &mut self,
            tensor: &Tensor,
            _activation: &[Q8KBlock],
            _fused: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.check_fail(&[tensor], "injected child failure")?;
            self.calls += 1;
            output.push(1.0);
            Ok(())
        }

        fn project_q8(
            &mut self,
            tensor: &Tensor,
            _activation: &[Q8Block],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.check_fail(&[tensor], "injected child failure")?;
            self.calls += 1;
            output.push(2.0);
            Ok(())
        }

        fn project_f32(
            &mut self,
            tensor: &Tensor,
            _activation: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.check_fail(&[tensor], "injected child failure")?;
            self.calls += 1;
            output.push(3.0);
            Ok(())
        }

        fn project_f32_group(
            &mut self,
            tensors: &[&Tensor],
            _activation: &[f32],
            _pinned: bool,
            outputs: &mut [&mut Vec<f32>],
        ) -> Result<()> {
            self.check_fail(tensors, "injected group failure")?;
            for output in outputs.iter_mut() {
                output.push(4.0);
            }
            self.calls += tensors.len();
            Ok(())
        }

        fn project_f32_tokens(
            &mut self,
            tensor: &Tensor,
            activations: &[Vec<f32>],
            _pinned: bool,
            outputs: &mut [Vec<f32>],
        ) -> Result<()> {
            self.check_fail(&[tensor], "injected token failure")?;
            for output in outputs.iter_mut() {
                output.push(5.0);
            }
            self.calls += activations.len();
            Ok(())
        }

        fn project_f32_pair_tokens(
            &mut self,
            tensors: [&Tensor; 2],
            activations: &[Vec<f32>],
            _pinned: bool,
            outputs_a: &mut [Vec<f32>],
            outputs_b: &mut [Vec<f32>],
        ) -> Result<()> {
            self.check_fail(&tensors, "injected pair token failure")?;
            for (out_a, out_b) in outputs_a.iter_mut().zip(outputs_b.iter_mut()) {
                out_a.push(6.0);
                out_b.push(6.5);
            }
            self.calls += activations.len() * 2;
            Ok(())
        }

        fn project_f32_triple_tokens(
            &mut self,
            tensors: [&Tensor; 3],
            activations: &[Vec<f32>],
            _pinned: bool,
            outputs_a: &mut [Vec<f32>],
            outputs_b: &mut [Vec<f32>],
            outputs_c: &mut [Vec<f32>],
        ) -> Result<()> {
            self.check_fail(&tensors, "injected triple token failure")?;
            for ((out_a, out_b), out_c) in outputs_a
                .iter_mut()
                .zip(outputs_b.iter_mut())
                .zip(outputs_c.iter_mut())
            {
                out_a.push(7.0);
                out_b.push(7.5);
                out_c.push(8.0);
            }
            self.calls += activations.len() * 3;
            Ok(())
        }

        fn supports_f32_ffn_swiglu(&self, _gate: &Tensor, _up: &Tensor) -> bool {
            true
        }

        fn project_f32_ffn_swiglu(
            &mut self,
            gate: &Tensor,
            up: &Tensor,
            _activation: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.check_fail(&[gate, up], "injected swiglu failure")?;
            output.push(9.0);
            self.calls += 2;
            Ok(())
        }

        fn project_f32_ffn_swiglu_tokens(
            &mut self,
            gate: &Tensor,
            up: &Tensor,
            activations: &[Vec<f32>],
            _pinned: bool,
            outputs: &mut [Vec<f32>],
        ) -> Result<()> {
            self.check_fail(&[gate, up], "injected swiglu token failure")?;
            for output in outputs.iter_mut() {
                output.push(9.5);
            }
            self.calls += activations.len() * 2;
            Ok(())
        }

        fn supports_f32_ffn_chain(&self, _tensors: [&Tensor; 3]) -> bool {
            true
        }

        fn project_f32_ffn_chain(
            &mut self,
            tensors: [&Tensor; 3],
            _activation: &[f32],
            _residual: Option<&[f32]>,
            _hadamard_block_size: Option<u32>,
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.check_fail(&tensors, "injected ffn chain failure")?;
            output.push(10.0);
            self.calls += 3;
            Ok(())
        }

        fn project_f32_ffn_chain_tokens(
            &mut self,
            tensors: [&Tensor; 3],
            activations: &[Vec<f32>],
            _residuals: Option<&[Vec<f32>]>,
            _hadamard_block_size: Option<u32>,
            _pinned: bool,
            outputs: &mut [Vec<f32>],
        ) -> Result<()> {
            self.check_fail(&tensors, "injected ffn chain token failure")?;
            for output in outputs.iter_mut() {
                output.push(10.5);
            }
            self.calls += activations.len() * 3;
            Ok(())
        }

        fn supports_f32_ffn_chain_lora(&self, _tensors: [&Tensor; 3]) -> bool {
            true
        }

        fn project_f32_ffn_chain_lora(
            &mut self,
            tensors: [&Tensor; 3],
            _activation: &[f32],
            _residual: Option<&[f32]>,
            _hadamard_block_size: Option<u32>,
            lora_a: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<f32> {
            self.check_fail(&tensors, "injected ffn chain lora failure")?;
            output.push(11.0);
            self.calls += 3;
            Ok(lora_a.first().copied().unwrap_or(1.25))
        }
    }

    fn tensor(name: &str) -> Tensor {
        Tensor {
            name: name.to_owned(),
            dimensions: vec![128, 4],
            kind: 142,
            data: Arc::<[u8]>::from([]).into(),
        }
    }

    #[test]
    fn x1_v73_placement_assigns_27_npu_and_37_adreno_layers() -> Result<()> {
        assert_eq!(crate::X1_V73_MAX_NPU_LAYERS, 27);
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuOpenCl)?;
        assert_eq!(plan.npu_layers, 27);
        assert_eq!(plan.gpu_layers, 37);
        assert_eq!(plan.cpu_layers, 0);
        assert_eq!(plan.npu_q2_projections, 168);
        assert_eq!(plan.gpu_q2_projections, 232);
        assert_eq!(plan.cpu_q2_projections, 0);
        assert!(plan_x1_v73_three_processor_placement(16, 4, AcceleratorTarget::OryonCpu).is_err());
        Ok(())
    }

    #[test]
    fn composite_executor_routes_groups_tracks_telemetry_and_latches_fault() -> Result<()> {
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuOpenCl)?;
        let mut npu = MockExecutor {
            id: "mock-htp-v73",
            capacity: Some(100),
            fail_on: None,
            tile_tokens: false,
            calls: 0,
        };
        let mut gpu = MockExecutor {
            id: "mock-adreno-x1-85",
            capacity: Some(200),
            fail_on: Some("blk.27.ffn_down.weight"),
            tile_tokens: true,
            calls: 0,
        };
        let mut composite = CompositeProjectionExecutor::new(&plan, &mut npu, &mut gpu)?;
        assert_eq!(composite.operation_capacity(), Some(300));
        assert!(!composite.supports_tile_tokens());

        let t0 = tensor("blk.0.attn_qkv.weight");
        let t26 = tensor("blk.26.ffn_up.weight");
        let t27_ok = tensor("blk.27.ffn_up.weight");
        let t63 = tensor("blk.63.ffn_gate.weight");
        let t27_fail = tensor("blk.27.ffn_down.weight");
        let out_of_range = tensor("blk.64.ffn_up.weight");

        let mut out = Vec::new();
        composite.project_f32(&t0, &[], true, &mut out)?;
        assert_eq!(out, [3.0]);
        composite.project_f32(&t27_ok, &[], true, &mut out)?;
        assert_eq!(out, [3.0]);
        assert!(!composite.supports_f32_group(&[&t26, &t27_ok]));
        assert!(composite.supports_f32_group(&[&t27_ok, &t63]));
        assert!(!composite.supports(&out_of_range));

        let mut g0 = Vec::new();
        let mut g1 = Vec::new();
        composite.project_f32_group(&[&t27_ok, &t63], &[], true, &mut [&mut g0, &mut g1])?;
        assert_eq!((g0, g1), (vec![4.0], vec![4.0]));
        assert_eq!(composite.telemetry().npu_projections, 1);
        assert_eq!(composite.telemetry().gpu_projections, 3);
        assert!(!composite.telemetry().faulted);

        assert!(
            composite
                .project_f32(&t27_fail, &[], true, &mut out)
                .is_err()
        );
        assert_eq!(out, [0.0_f32; 0]);
        assert!(composite.telemetry().faulted);
        assert_eq!(composite.operation_capacity(), Some(0));
        assert!(!composite.supports_f32(&t0));
        assert!(composite.project_f32(&t0, &[], true, &mut out).is_err());
        Ok(())
    }

    #[test]
    fn composite_forwards_tile_token_projections() -> Result<()> {
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let mut npu = MockExecutor {
            id: "mock-htp",
            capacity: Some(100),
            fail_on: None,
            tile_tokens: true,
            calls: 0,
        };
        let mut gpu = MockExecutor {
            id: "mock-adreno",
            capacity: Some(200),
            fail_on: Some("blk.30.ffn_down.weight"),
            tile_tokens: true,
            calls: 0,
        };
        let mut composite = CompositeProjectionExecutor::new(&plan, &mut npu, &mut gpu)?;
        assert!(composite.supports_tile_tokens());

        let npu_gate = tensor("blk.3.ffn_gate.weight");
        let gpu_gate = tensor("blk.29.ffn_gate.weight");
        let gpu_up = tensor("blk.29.ffn_up.weight");
        let gpu_down = tensor("blk.29.ffn_down.weight");

        let acts = vec![vec![1.0], vec![2.0]];
        let mut out_a = vec![Vec::new(); 2];
        let mut out_b = vec![Vec::new(); 2];
        let mut out_c = vec![Vec::new(); 2];
        composite.project_f32_tokens(&npu_gate, &acts, true, &mut out_a)?;
        assert_eq!(out_a, [vec![5.0], vec![5.0]]);
        composite.project_f32_pair_tokens(
            [&gpu_gate, &gpu_up],
            &acts,
            true,
            &mut out_a,
            &mut out_b,
        )?;
        assert_eq!(out_a, [vec![6.0], vec![6.0]]);
        assert_eq!(out_b, [vec![6.5], vec![6.5]]);
        composite.project_f32_triple_tokens(
            [&gpu_gate, &gpu_up, &gpu_down],
            &acts,
            true,
            &mut out_a,
            &mut out_b,
            &mut out_c,
        )?;
        assert_eq!(out_c, [vec![8.0], vec![8.0]]);
        assert_eq!(composite.telemetry().npu_projections, 2);
        assert_eq!(composite.telemetry().gpu_projections, 10);
        Ok(())
    }

    #[test]
    fn composite_forwards_ffn_swiglu_chain_and_lora_routes() -> Result<()> {
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let mut npu = MockExecutor {
            id: "mock-htp",
            capacity: Some(100),
            fail_on: None,
            tile_tokens: true,
            calls: 0,
        };
        let mut gpu = MockExecutor {
            id: "mock-adreno",
            capacity: Some(200),
            fail_on: Some("blk.30.ffn_down.weight"),
            tile_tokens: true,
            calls: 0,
        };
        let mut composite = CompositeProjectionExecutor::new(&plan, &mut npu, &mut gpu)?;

        let npu_gate = tensor("blk.3.ffn_gate.weight");
        let npu_up = tensor("blk.3.ffn_up.weight");
        let npu_down = tensor("blk.3.ffn_down.weight");
        let gpu_gate = tensor("blk.29.ffn_gate.weight");
        let gpu_up = tensor("blk.29.ffn_up.weight");
        let gpu_down = tensor("blk.29.ffn_down.weight");
        let gpu_fail_down = tensor("blk.30.ffn_down.weight");

        assert!(composite.supports_f32_ffn_swiglu(&npu_gate, &npu_up));
        assert!(!composite.supports_f32_ffn_swiglu(&npu_gate, &gpu_up));
        assert!(composite.supports_f32_ffn_chain([&gpu_gate, &gpu_up, &gpu_down]));
        assert!(!composite.supports_f32_ffn_chain([&npu_gate, &gpu_up, &gpu_down]));
        assert!(composite.supports_f32_ffn_chain_lora([&gpu_gate, &gpu_up, &gpu_down]));

        let acts = vec![vec![1.0], vec![2.0]];
        let mut out_a = vec![Vec::new(); 2];
        let mut single = Vec::new();
        composite.project_f32_ffn_swiglu(&npu_gate, &npu_up, &[], true, &mut single)?;
        assert_eq!(single, [9.0]);
        composite.project_f32_ffn_swiglu_tokens(&gpu_gate, &gpu_up, &acts, true, &mut out_a)?;
        assert_eq!(out_a, [vec![9.5], vec![9.5]]);

        composite.project_f32_ffn_chain(
            [&npu_gate, &npu_up, &npu_down],
            &[],
            None,
            Some(128),
            true,
            &mut single,
        )?;
        assert_eq!(single, [10.0]);
        composite.project_f32_ffn_chain_tokens(
            [&gpu_gate, &gpu_up, &gpu_down],
            &acts,
            None,
            Some(128),
            true,
            &mut out_a,
        )?;
        assert_eq!(out_a, [vec![10.5], vec![10.5]]);

        let dot = composite.project_f32_ffn_chain_lora(
            [&gpu_gate, &gpu_up, &gpu_down],
            &[],
            None,
            Some(128),
            &[2.5],
            true,
            &mut single,
        )?;
        assert_eq!(dot, 2.5);
        assert_eq!(single, [11.0]);
        assert_eq!(composite.telemetry().npu_projections, 5);
        assert_eq!(composite.telemetry().gpu_projections, 13);
        assert!(!composite.telemetry().faulted);

        let gpu_fail_gate = tensor("blk.30.ffn_gate.weight");
        let gpu_fail_up = tensor("blk.30.ffn_up.weight");
        assert!(
            composite
                .project_f32_ffn_chain_lora(
                    [&gpu_fail_gate, &gpu_fail_up, &gpu_fail_down],
                    &[],
                    None,
                    Some(128),
                    &[2.5],
                    true,
                    &mut single,
                )
                .is_err()
        );
        assert_eq!(single, [0.0_f32; 0]);
        assert!(composite.telemetry().faulted);
        assert!(!composite.supports_tile_tokens());
        assert!(!composite.supports_f32_ffn_chain([&npu_gate, &npu_up, &npu_down]));
        Ok(())
    }

    #[test]
    fn owned_composite_executor_forwards_and_tracks_telemetry() -> Result<()> {
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let npu = MockExecutor {
            id: "mock-htp-owned",
            capacity: Some(50),
            fail_on: None,
            tile_tokens: true,
            calls: 0,
        };
        let gpu = MockExecutor {
            id: "mock-adreno-owned",
            capacity: Some(75),
            fail_on: None,
            tile_tokens: true,
            calls: 0,
        };
        let mut owned = OwnedCompositeProjectionExecutor::new(&plan, npu, gpu)?;
        assert_eq!(owned.operation_capacity(), Some(125));
        assert!(owned.supports_tile_tokens());

        let npu_gate = tensor("blk.1.ffn_gate.weight");
        let gpu_gate = tensor("blk.40.ffn_gate.weight");
        let gpu_up = tensor("blk.40.ffn_up.weight");
        let gpu_down = tensor("blk.40.ffn_down.weight");
        let mut out = Vec::new();
        owned.project_f32(&npu_gate, &[], true, &mut out)?;
        assert_eq!(out, [3.0]);
        let dot = owned.project_f32_ffn_chain_lora(
            [&gpu_gate, &gpu_up, &gpu_down],
            &[],
            None,
            None,
            &[3.75],
            true,
            &mut out,
        )?;
        assert_eq!(dot, 3.75);
        assert_eq!(out, [11.0]);
        assert_eq!(owned.telemetry().npu_projections, 1);
        assert_eq!(owned.telemetry().gpu_projections, 3);
        Ok(())
    }

    #[test]
    fn hybrid_prefill_coordinator_advances_in_order_and_rejects_skips() -> Result<()> {
        let schedule = plan_hybrid_prefill_pipeline(64, 27, 20, 8)?;
        let mut coordinator = HybridPrefillCoordinator::new(schedule);
        assert!(!coordinator.is_complete());
        assert!(coordinator.record_next_step(1).is_err());
        for step in 0..4 {
            let _ = coordinator.record_next_step(step)?;
        }
        assert!(coordinator.is_complete());
        assert_eq!(coordinator.completed_steps(), 4);
        assert_eq!(coordinator.npu_steps_completed(), 3);
        assert_eq!(coordinator.gpu_steps_completed(), 3);
        assert!(coordinator.record_next_step(4).is_err());
        Ok(())
    }

    #[test]
    fn serial_prefill_binds_contiguous_tiles_to_one_generation() -> Result<()> {
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let mut composite = OwnedCompositeProjectionExecutor::new(
            &plan,
            MockExecutor {
                id: "hexagon",
                capacity: None,
                fail_on: None,
                tile_tokens: false,
                calls: 0,
            },
            MockExecutor {
                id: "adreno",
                capacity: None,
                fail_on: Some("blk.40.ffn_down.weight"),
                tile_tokens: true,
                calls: 0,
            },
        )?;
        let baseline = composite.identity().to_owned();
        composite.enable_serial_prefill(8)?;
        assert_ne!(composite.identity(), baseline);
        assert!(composite.supports_tile_tokens());
        assert_eq!(composite.prefill_handoff_layer(), Some(27));
        let begin = |position, tokens| PrefillTileEvent::Begin {
            position,
            tokens,
            layers: 64,
        };
        assert!(composite.prefill_tile_event(begin(5, 8)).is_err());
        composite.begin_prefill_request()?;
        assert!(composite.begin_prefill_request().is_err());
        assert!(composite.prefill_tile_event(begin(5, 9)).is_err());
        composite.prefill_tile_event(begin(5, 8))?;
        assert!(
            composite
                .prefill_tile_event(PrefillTileEvent::Finish)
                .is_err()
        );
        composite.prefill_tile_event(PrefillTileEvent::Handoff)?;
        assert!(
            composite
                .prefill_tile_event(PrefillTileEvent::Handoff)
                .is_err()
        );
        composite.prefill_tile_event(PrefillTileEvent::Finish)?;
        assert!(composite.prefill_tile_event(begin(12, 2)).is_err());
        composite.prefill_tile_event(begin(13, 2))?;
        composite.prefill_tile_event(PrefillTileEvent::Handoff)?;
        composite.prefill_tile_event(PrefillTileEvent::Abort)?;
        let telemetry = composite
            .finish_prefill_request()
            .ok_or_else(|| invalid("missing serial prefill telemetry"))?;
        assert_eq!(telemetry.generation, 1);
        assert_eq!(telemetry.handoffs, 2);
        assert_eq!(telemetry.completed_tiles, 1);
        assert_eq!(telemetry.completed_tokens, 8);
        assert_eq!(telemetry.aborted_tiles, 1);

        composite.begin_prefill_request()?;
        composite.prefill_tile_event(begin(0, 1))?;
        let telemetry = composite
            .finish_prefill_request()
            .ok_or_else(|| invalid("missing serial prefill telemetry"))?;
        assert_eq!(telemetry.generation, 2);
        assert_eq!(telemetry.completed_tiles, 0);
        assert_eq!(telemetry.aborted_tiles, 1);
        assert!(composite.finish_prefill_request().is_none());
        let faulting = tensor("blk.40.ffn_down.weight");
        assert!(
            composite
                .project_f32(&faulting, &[], true, &mut Vec::new())
                .is_err()
        );
        assert!(composite.serial_prefill_requires_teardown());
        assert!(composite.begin_prefill_request().is_err());
        Ok(())
    }

    struct CompositePtq1Submitter;

    impl hexagon_native_rpc::NativeQ2Submitter for CompositePtq1Submitter {
        fn submit(
            &mut self,
            columns: usize,
            rows: usize,
            weights: &[u8],
            activation: &[f32],
            output: &mut [f32],
        ) -> std::result::Result<(), hexagon_native_rpc::Error> {
            assert!(columns >= 128 && columns.is_multiple_of(128));
            assert!(rows >= 32 && rows.is_multiple_of(32));
            assert_eq!(weights.len(), rows * (columns / 128) * 36);
            assert_eq!(activation.len(), columns);
            output.fill(9.25);
            Ok(())
        }
    }

    fn tensor_with_dims(name: &str, kind: u32, columns: usize, rows: usize) -> Tensor {
        let block_bytes = if kind == 143 { 28 } else { 34 };
        let mut block = vec![0_u8; block_bytes];
        if kind == 143 {
            block[26..28].copy_from_slice(&0x3C00_u16.to_le_bytes());
        } else {
            block[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
        }
        let blocks = rows * (columns / 128);
        let mut data = Vec::with_capacity(blocks * block_bytes);
        for _ in 0..blocks {
            data.extend_from_slice(&block);
        }
        Tensor {
            name: name.to_owned(),
            dimensions: vec![columns, rows],
            kind,
            data: Arc::<[u8]>::from(data).into(),
        }
    }

    #[test]
    fn ptq1_and_pq2_composite_routing_with_x1_v73_and_native_q2_npu() -> Result<()> {
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuOpenCl)?;
        let limits = hexagon_native_rpc::NativeQ2ProjectionLimits::new(
            256,
            32,
            16,
            std::time::Duration::from_secs(4),
        )
        .map_err(|_| invalid("limits"))?;
        let mut npu = crate::NativeQ2Executor::new(CompositePtq1Submitter, limits, 1024 * 1024);
        let mut gpu = MockExecutor {
            id: "adreno-ptq1-gpu",
            capacity: Some(128),
            fail_on: None,
            tile_tokens: false,
            calls: 0,
        };
        let mut composite = CompositeProjectionExecutor::new(&plan, &mut npu, &mut gpu)?;

        let npu_ptq1 = tensor_with_dims("blk.0.ffn_up.weight", 143, 256, 32);
        let npu_pq2 = tensor_with_dims("blk.1.ffn_gate.weight", 142, 256, 32);
        let gpu_ptq1 = tensor_with_dims("blk.27.ffn_up.weight", 143, 256, 32);
        assert!(composite.supports_f32(&npu_ptq1));
        assert!(composite.supports_f32(&npu_pq2));
        assert!(composite.supports_f32(&gpu_ptq1));

        let mut out = Vec::new();
        composite.project_f32(&npu_ptq1, &vec![1.0_f32; 256], true, &mut out)?;
        assert_eq!(out, [9.25; 32]);
        composite.project_f32(&npu_pq2, &vec![1.0_f32; 256], true, &mut out)?;
        assert_eq!(out, [9.25; 32]);
        composite.project_f32(&gpu_ptq1, &vec![1.0_f32; 256], true, &mut out)?;
        assert_eq!(out, [3.0]);
        assert_eq!(composite.telemetry().npu_projections, 2);
        assert_eq!(composite.telemetry().gpu_projections, 1);
        assert!(!composite.telemetry().faulted);
        Ok(())
    }

    fn build_vtcm_ptq1_test_model() -> bonsai_prism_runtime::model::Model {
        let mut tensors = std::collections::BTreeMap::new();
        for layer_idx in 0..4_usize {
            let kind = if layer_idx.is_multiple_of(2) {
                143
            } else {
                142
            };
            let suffixes: &[&str] = if (layer_idx + 1).is_multiple_of(4) {
                &[
                    "ffn_up.weight",
                    "ffn_gate.weight",
                    "ffn_down.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                ]
            } else {
                &[
                    "ffn_up.weight",
                    "ffn_gate.weight",
                    "ffn_down.weight",
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_out.weight",
                ]
            };
            for &suffix in suffixes {
                let name = format!("blk.{layer_idx}.{suffix}");
                let t = tensor_with_dims(&name, kind, 256, 32);
                tensors.insert(name, t);
            }
        }
        bonsai_prism_runtime::model::Model {
            identity: "composite-vtcm-ptq1-model".into(),
            metadata: std::collections::BTreeMap::new(),
            tensors,
        }
    }

    #[test]
    fn owned_composite_routes_vtcm_planned_ptq1_and_overflow_layers() -> Result<()> {
        let model = build_vtcm_ptq1_test_model();
        // 13 * 2304 = 29_952 bytes fits blk.0 (6 * 2304 = 13_824) and blk.1 (6 * 2304 = 13_824 -> 27_648 total),
        // leaving 2_304 < 13_824 so blk.2..4 overflow to GPU cleanly.
        let vtcm_plan =
            crate::plan_native_q2_layers_for_budget(&model, 73, 29_952, 1, 4 * 1024 * 1024)?;
        assert_eq!(vtcm_plan.admitted_layers, 2);
        assert_eq!(vtcm_plan.npu_projections.len(), 12);
        assert_eq!(vtcm_plan.overflow_projections.len(), 13);

        let het_plan = crate::plan_three_processor_placement(
            vtcm_plan.total_layers,
            vtcm_plan.admitted_layers,
            vtcm_plan.total_layers - vtcm_plan.admitted_layers,
            4,
            AcceleratorTarget::AdrenoGpuOpenCl,
        )?;
        let limits = hexagon_native_rpc::NativeQ2ProjectionLimits::new(
            256,
            32,
            16,
            std::time::Duration::from_secs(4),
        )
        .map_err(|_| invalid("limits"))?;
        let npu_names: Vec<&str> = vtcm_plan
            .npu_projections
            .iter()
            .map(String::as_str)
            .collect();
        let mut npu = crate::NativeQ2Executor::new(CompositePtq1Submitter, limits, 1024 * 1024);
        let mut placed_npu = crate::PlacedProjectionExecutor::new(&mut npu, &model, &npu_names)?;
        assert!(placed_npu.supports_f32(&model.tensors["blk.0.ffn_up.weight"]));
        assert!(placed_npu.supports_f32(&model.tensors["blk.1.ffn_gate.weight"]));
        assert!(!placed_npu.supports_f32(&model.tensors["blk.2.ffn_up.weight"]));
        let mut gpu = MockExecutor {
            id: "adreno-overflow",
            capacity: Some(64),
            fail_on: None,
            tile_tokens: false,
            calls: 0,
        };
        let mut composite = CompositeProjectionExecutor::new(&het_plan, &mut placed_npu, &mut gpu)?;
        let mut out = Vec::new();
        composite.project_f32(
            &model.tensors["blk.0.ffn_up.weight"],
            &vec![1.0_f32; 256],
            true,
            &mut out,
        )?;
        assert_eq!(out, [9.25; 32]);
        composite.project_f32(
            &model.tensors["blk.1.ffn_gate.weight"],
            &vec![1.0_f32; 256],
            true,
            &mut out,
        )?;
        assert_eq!(out, [9.25; 32]);
        composite.project_f32(
            &model.tensors["blk.2.ffn_up.weight"],
            &vec![1.0_f32; 256],
            true,
            &mut out,
        )?;
        assert_eq!(out, [3.0]);
        assert_eq!(composite.telemetry().npu_projections, 2);
        assert_eq!(composite.telemetry().gpu_projections, 1);

        let hexagon_child =
            crate::NativeQ2Executor::new(CompositePtq1Submitter, limits, 1024 * 1024);
        let adreno_child = MockExecutor {
            id: "adreno-owned-overflow",
            capacity: Some(64),
            fail_on: None,
            tile_tokens: false,
            calls: 0,
        };
        let mut owned =
            OwnedCompositeProjectionExecutor::new(&het_plan, hexagon_child, adreno_child)?;
        owned.project_f32(
            &model.tensors["blk.0.ffn_up.weight"],
            &vec![1.0_f32; 256],
            true,
            &mut out,
        )?;
        assert_eq!(out, [9.25; 32]);
        assert_eq!(owned.telemetry().npu_projections, 1);
        Ok(())
    }

    struct CompositeResidentSubmitter {
        registry: hexagon_native_rpc::NativeQ2WeightRegistry,
    }

    impl hexagon_native_rpc::NativeQ2Submitter for CompositeResidentSubmitter {
        fn residency_capacity_bytes(&self) -> usize {
            self.registry.remaining_bytes()
        }

        fn prepare_weights(
            &mut self,
            columns: usize,
            rows: usize,
            weights: &[u8],
        ) -> std::result::Result<
            Option<hexagon_native_rpc::NativeQ2WeightHandle>,
            hexagon_native_rpc::Error,
        > {
            self.registry.prepare(columns, rows, weights)
        }

        fn submit(
            &mut self,
            _columns: usize,
            _rows: usize,
            _weights: &[u8],
            _activation: &[f32],
            _output: &mut [f32],
        ) -> std::result::Result<(), hexagon_native_rpc::Error> {
            Err(hexagon_native_rpc::Error::Contract)
        }

        fn submit_resident(
            &mut self,
            handle: &hexagon_native_rpc::NativeQ2WeightHandle,
            activation: &[f32],
            output: &mut [f32],
        ) -> std::result::Result<(), hexagon_native_rpc::Error> {
            self.registry.range(handle)?;
            if activation.len() != handle.columns() || output.len() != handle.rows() {
                return Err(hexagon_native_rpc::Error::Contract);
            }
            output.fill(9.25);
            Ok(())
        }
    }

    #[test]
    fn owned_composite_forwards_host_weight_release_only_to_resident_npu() -> Result<()> {
        let model = build_vtcm_ptq1_test_model();
        let vtcm_plan =
            crate::plan_native_q2_layers_for_budget(&model, 73, 29_952, 1, 4 * 1024 * 1024)?;
        let het_plan = crate::plan_three_processor_placement(
            vtcm_plan.total_layers,
            vtcm_plan.admitted_layers,
            vtcm_plan.total_layers - vtcm_plan.admitted_layers,
            4,
            AcceleratorTarget::AdrenoGpuVulkan,
        )?;
        let limits = hexagon_native_rpc::NativeQ2ProjectionLimits::new(
            256,
            32,
            16,
            std::time::Duration::from_secs(4),
        )
        .map_err(|_| invalid("limits"))?
        .with_resident_weights(65_536)
        .map_err(|_| invalid("residency"))?;
        let submitter = CompositeResidentSubmitter {
            registry: hexagon_native_rpc::NativeQ2WeightRegistry::new(65_536)
                .map_err(|_| invalid("registry"))?,
        };
        let mut npu = crate::NativeQ2Executor::new(submitter, limits, 1024 * 1024)
            .with_resident_weights(4096)?;
        let mut npu_up = model.tensors["blk.0.ffn_up.weight"].clone();
        let mut gpu_up = model.tensors["blk.2.ffn_up.weight"].clone();
        npu.select_and_prewarm_tensors(&[npu_up.clone()])?;

        let gpu = MockExecutor {
            id: "adreno-no-host-release",
            capacity: Some(64),
            fail_on: None,
            tile_tokens: false,
            calls: 0,
        };
        let mut owned = OwnedCompositeProjectionExecutor::new(&het_plan, npu, gpu)?;

        let orig_npu_data = npu_up.data.clone();
        let before_release_refs = TensorBytes::strong_count(&orig_npu_data);
        assert_eq!(before_release_refs, 5);
        let npu_token = TensorBytes::default();
        assert!(owned.release_host_weight_binding(&npu_up, &npu_token));
        npu_up.data = npu_token;
        assert_eq!(
            TensorBytes::strong_count(&orig_npu_data),
            before_release_refs - 3
        );
        assert!(owned.has_released_host_weight(&npu_up));

        // MockExecutor on GPU does not opt in to host-weight release, leaving overflow intact.
        let gpu_token = TensorBytes::default();
        assert!(!owned.release_host_weight_binding(&gpu_up, &gpu_token));
        assert!(!owned.has_released_host_weight(&gpu_up));
        gpu_up.data = TensorBytes::default();
        assert!(!owned.has_released_host_weight(&gpu_up));

        let mut out = Vec::new();
        owned.project_f32(&npu_up, &vec![1.0_f32; 256], true, &mut out)?;
        assert_eq!(out, [9.25; 32]);
        assert_eq!(owned.telemetry().npu_projections, 1);
        Ok(())
    }

    struct CpuMathPartitionExecutor {
        id: &'static str,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl CpuMathPartitionExecutor {
        fn matvec(tensor: &Tensor, activation: &[f32], output: &mut Vec<f32>) -> Result<()> {
            let mut scratch = bonsai_prism_runtime::kernels::MatvecScratch::with_backend(
                bonsai_prism_runtime::kernels::MatvecBackend::Scalar,
            );
            bonsai_prism_runtime::kernels::matvec_into(tensor, activation, output, &mut scratch)
        }
    }

    impl Pq2ProjectionExecutor for CpuMathPartitionExecutor {
        fn identity(&self) -> &str {
            self.id
        }

        fn supports(&self, _tensor: &Tensor) -> bool {
            false
        }

        fn project(
            &mut self,
            _tensor: &Tensor,
            _activation: &[Q8KBlock],
            _fused: bool,
            _output: &mut Vec<f32>,
        ) -> Result<()> {
            Err(invalid("unexpected quantized submission"))
        }

        fn supports_f32(&self, tensor: &Tensor) -> bool {
            tensor.kind == 142
        }

        fn project_f32(
            &mut self,
            tensor: &Tensor,
            activation: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Self::matvec(tensor, activation, output)
        }

        fn supports_f32_ffn_swiglu(&self, gate: &Tensor, up: &Tensor) -> bool {
            gate.kind == 142 && up.kind == 142
        }

        fn project_f32_ffn_swiglu(
            &mut self,
            gate: &Tensor,
            up: &Tensor,
            activation: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut gate_out = Vec::new();
            Self::matvec(gate, activation, &mut gate_out)?;
            Self::matvec(up, activation, output)?;
            for (up_val, &gate_val) in output.iter_mut().zip(&gate_out) {
                *up_val *= bonsai_prism_runtime::kernels::silu(gate_val);
            }
            Ok(())
        }

        fn supports_f32_ffn_chain(&self, tensors: [&Tensor; 3]) -> bool {
            tensors.iter().all(|tensor| tensor.kind == 142)
        }

        fn project_f32_ffn_chain(
            &mut self,
            [gate, up, down]: [&Tensor; 3],
            activation: &[f32],
            residual: Option<&[f32]>,
            hadamard_block_size: Option<u32>,
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut gate_out = Vec::new();
            let mut mid = Vec::new();
            Self::matvec(gate, activation, &mut gate_out)?;
            Self::matvec(up, activation, &mut mid)?;
            for (up_val, &gate_val) in mid.iter_mut().zip(&gate_out) {
                *up_val *= bonsai_prism_runtime::kernels::silu(gate_val);
            }
            if let Some(block_size) = hadamard_block_size {
                let block = usize::try_from(block_size)?;
                for chunk in mid.chunks_exact_mut(block) {
                    bonsai_prism_runtime::kernels::hadamard(chunk)?;
                }
            }
            Self::matvec(down, &mid, output)?;
            if let Some(res) = residual {
                for (out_val, &res_val) in output.iter_mut().zip(res) {
                    *out_val += res_val;
                }
            }
            Ok(())
        }
    }

    fn composite_five_family_pq2_tensor(name: &str, cols: usize, rows: usize, seed: u8) -> Tensor {
        let mut block = [0_u8; 34];
        block[0..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
        for (idx, byte) in block[2..].iter_mut().enumerate() {
            *byte = seed.wrapping_add(u8::try_from(idx * 7).unwrap_or(0));
        }
        let blocks = rows * (cols / 128);
        let mut data = Vec::with_capacity(blocks * 34);
        for _ in 0..blocks {
            data.extend_from_slice(&block);
        }
        Tensor {
            name: name.to_owned(),
            dimensions: vec![cols, rows],
            kind: 142,
            data: Arc::<[u8]>::from(data).into(),
        }
    }

    fn composite_five_family_f32_tensor(name: &str, dims: &[usize], val: f32) -> Tensor {
        let len: usize = dims.iter().product();
        let bytes: Vec<u8> = (0..len)
            .flat_map(|idx| {
                let signed = if idx % 2 == 0 { val } else { -val * 0.5 };
                signed.to_le_bytes()
            })
            .collect();
        Tensor {
            name: name.to_owned(),
            dimensions: dims.to_vec(),
            kind: 0,
            data: Arc::<[u8]>::from(bytes).into(),
        }
    }

    fn insert_composite_hadamard_metadata(
        metadata: &mut std::collections::BTreeMap<String, bonsai_gguf::MetadataValue>,
        mixed_signs: bool,
    ) {
        use bonsai_gguf::MetadataValue;

        let signs: Vec<i32> = if mixed_signs {
            (0..128_usize)
                .map(|i| if (i * 5 + i / 4) % 3 == 0 { -1 } else { 1 })
                .collect()
        } else {
            vec![1; 128]
        };
        for (k, v) in [
            ("prism.hadamard.version", MetadataValue::from(1_u32)),
            ("prism.hadamard.block_size", MetadataValue::from(32_u32)),
            (
                "prism.hadamard.transform",
                MetadataValue::from("normalized-sylvester-walsh-hadamard"),
            ),
            (
                "prism.hadamard.axis",
                MetadataValue::from("input-last-dimension"),
            ),
            ("prism.hadamard.sign_mode", MetadataValue::from("explicit")),
            (
                "prism.hadamard.sign_widths",
                MetadataValue::from(vec![128_u32]),
            ),
            ("prism.hadamard.sign_values", MetadataValue::from(signs)),
            (
                "prism.hadamard.weight_names",
                MetadataValue::from(vec![
                    "blk.0.ffn_down.weight",
                    "blk.1.ffn_down.weight",
                    "blk.2.ffn_down.weight",
                    "blk.3.ffn_down.weight",
                    "blk.0.ssm_out.weight",
                    "blk.1.ssm_out.weight",
                    "blk.2.ssm_out.weight",
                    "blk.3.attn_q.weight",
                    "blk.3.attn_k.weight",
                    "blk.3.attn_v.weight",
                    "blk.3.attn_output.weight",
                ]),
            ),
        ] {
            metadata.insert(k.to_owned(), v);
        }
    }

    fn composite_five_family_metadata(
        mixed_signs: bool,
    ) -> std::collections::BTreeMap<String, bonsai_gguf::MetadataValue> {
        use std::collections::BTreeMap;

        use bonsai_gguf::MetadataValue;

        let mut metadata = BTreeMap::from([
            (
                "general.architecture".to_owned(),
                MetadataValue::from("qwen35"),
            ),
            ("qwen35.block_count".to_owned(), MetadataValue::from(4_u32)),
            (
                "qwen35.context_length".to_owned(),
                MetadataValue::from(32_u32),
            ),
            (
                "qwen35.embedding_length".to_owned(),
                MetadataValue::from(128_u32),
            ),
            (
                "qwen35.feed_forward_length".to_owned(),
                MetadataValue::from(128_u32),
            ),
            (
                "qwen35.attention.head_count".to_owned(),
                MetadataValue::from(1_u32),
            ),
            (
                "qwen35.attention.head_count_kv".to_owned(),
                MetadataValue::from(1_u32),
            ),
            (
                "qwen35.attention.key_length".to_owned(),
                MetadataValue::from(128_u32),
            ),
            (
                "qwen35.attention.value_length".to_owned(),
                MetadataValue::from(128_u32),
            ),
            (
                "qwen35.rope.dimension_count".to_owned(),
                MetadataValue::from(64_u32),
            ),
            (
                "qwen35.rope.freq_base".to_owned(),
                MetadataValue::from(10_000.0_f32),
            ),
            (
                "qwen35.attention.layer_norm_rms_epsilon".to_owned(),
                MetadataValue::from(1e-6_f32),
            ),
            (
                "qwen35.full_attention_interval".to_owned(),
                MetadataValue::from(4_u32),
            ),
            (
                "qwen35.ssm.state_size".to_owned(),
                MetadataValue::from(128_u32),
            ),
            (
                "qwen35.ssm.group_count".to_owned(),
                MetadataValue::from(1_u32),
            ),
            (
                "qwen35.ssm.time_step_rank".to_owned(),
                MetadataValue::from(1_u32),
            ),
            (
                "qwen35.ssm.inner_size".to_owned(),
                MetadataValue::from(128_u32),
            ),
            (
                "qwen35.ssm.conv_kernel".to_owned(),
                MetadataValue::from(4_u32),
            ),
            (
                "qwen35.rope.dimension_sections".to_owned(),
                MetadataValue::from(vec![32_u32, 0, 0, 0]),
            ),
            (
                "qwen35.attention.recurrent_layers".to_owned(),
                MetadataValue::from(vec![true, true, true, false]),
            ),
        ]);
        insert_composite_hadamard_metadata(&mut metadata, mixed_signs);
        metadata
    }

    fn insert_composite_recurrent_tensors(
        tensors: &mut std::collections::BTreeMap<String, Tensor>,
        p: &str,
        seed: u8,
        ones: &(impl Fn(&str, usize) -> Tensor + ?Sized),
    ) {
        for (suffix, tensor) in [
            (
                "attn_qkv.weight",
                composite_five_family_pq2_tensor(
                    &format!("{p}.attn_qkv.weight"),
                    128,
                    384,
                    seed + 4,
                ),
            ),
            (
                "attn_gate.weight",
                composite_five_family_pq2_tensor(
                    &format!("{p}.attn_gate.weight"),
                    128,
                    128,
                    seed + 5,
                ),
            ),
            (
                "ssm_conv1d.weight",
                composite_five_family_f32_tensor(
                    &format!("{p}.ssm_conv1d.weight"),
                    &[4, 384],
                    0.125,
                ),
            ),
            (
                "ssm_dt.bias",
                composite_five_family_f32_tensor(&format!("{p}.ssm_dt.bias"), &[1], 0.125),
            ),
            (
                "ssm_a",
                composite_five_family_f32_tensor(&format!("{p}.ssm_a"), &[1], -0.5),
            ),
            (
                "ssm_beta.weight",
                composite_five_family_f32_tensor(
                    &format!("{p}.ssm_beta.weight"),
                    &[128, 1],
                    0.0625,
                ),
            ),
            (
                "ssm_alpha.weight",
                composite_five_family_f32_tensor(
                    &format!("{p}.ssm_alpha.weight"),
                    &[128, 1],
                    -0.0625,
                ),
            ),
            (
                "ssm_norm.weight",
                ones(&format!("{p}.ssm_norm.weight"), 128),
            ),
            (
                "ssm_out.weight",
                composite_five_family_pq2_tensor(
                    &format!("{p}.ssm_out.weight"),
                    128,
                    128,
                    seed + 6,
                ),
            ),
        ] {
            tensors.insert(format!("{p}.{suffix}"), tensor);
        }
    }

    fn insert_composite_layer_tensors(
        tensors: &mut std::collections::BTreeMap<String, Tensor>,
        layer: usize,
        ones: &(impl Fn(&str, usize) -> Tensor + ?Sized),
    ) {
        let p = format!("blk.{layer}");
        let seed = u8::try_from(layer * 16).unwrap_or(0);
        for (suffix, tensor) in [
            (
                "attn_norm.weight",
                ones(&format!("{p}.attn_norm.weight"), 128),
            ),
            (
                "post_attention_norm.weight",
                ones(&format!("{p}.post_attention_norm.weight"), 128),
            ),
            (
                "ffn_up.weight",
                composite_five_family_pq2_tensor(&format!("{p}.ffn_up.weight"), 128, 128, seed + 1),
            ),
            (
                "ffn_gate.weight",
                composite_five_family_pq2_tensor(
                    &format!("{p}.ffn_gate.weight"),
                    128,
                    128,
                    seed + 2,
                ),
            ),
            (
                "ffn_down.weight",
                composite_five_family_pq2_tensor(
                    &format!("{p}.ffn_down.weight"),
                    128,
                    128,
                    seed + 3,
                ),
            ),
        ] {
            tensors.insert(format!("{p}.{suffix}"), tensor);
        }
        if layer < 3 {
            insert_composite_recurrent_tensors(tensors, &p, seed, ones);
        } else {
            for (suffix, tensor) in [
                (
                    "attn_q.weight",
                    composite_five_family_pq2_tensor(
                        &format!("{p}.attn_q.weight"),
                        128,
                        256,
                        seed + 4,
                    ),
                ),
                (
                    "attn_k.weight",
                    composite_five_family_pq2_tensor(
                        &format!("{p}.attn_k.weight"),
                        128,
                        128,
                        seed + 5,
                    ),
                ),
                (
                    "attn_v.weight",
                    composite_five_family_pq2_tensor(
                        &format!("{p}.attn_v.weight"),
                        128,
                        128,
                        seed + 6,
                    ),
                ),
                (
                    "attn_output.weight",
                    composite_five_family_pq2_tensor(
                        &format!("{p}.attn_output.weight"),
                        128,
                        128,
                        seed + 7,
                    ),
                ),
                (
                    "attn_q_norm.weight",
                    ones(&format!("{p}.attn_q_norm.weight"), 128),
                ),
                (
                    "attn_k_norm.weight",
                    ones(&format!("{p}.attn_k_norm.weight"), 128),
                ),
            ] {
                tensors.insert(format!("{p}.{suffix}"), tensor);
            }
        }
    }

    fn build_composite_five_family_model(mixed_signs: bool) -> bonsai_prism_runtime::model::Model {
        use std::collections::BTreeMap;

        let metadata = composite_five_family_metadata(mixed_signs);
        let ones = |name: &str, len: usize| Tensor {
            name: name.to_owned(),
            dimensions: vec![len],
            kind: 0,
            data: Arc::<[u8]>::from(
                vec![1.0_f32; len]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .into(),
        };
        let mut tensors = BTreeMap::from([
            (
                "token_embd.weight".to_owned(),
                composite_five_family_f32_tensor("token_embd.weight", &[128, 4], 0.25),
            ),
            (
                "output.weight".to_owned(),
                composite_five_family_f32_tensor("output.weight", &[128, 4], -0.25),
            ),
            (
                "output_norm.weight".to_owned(),
                ones("output_norm.weight", 128),
            ),
        ]);
        for layer in 0..4_usize {
            insert_composite_layer_tensors(&mut tensors, layer, &ones);
        }
        bonsai_prism_runtime::model::Model {
            metadata,
            tensors,
            identity: if mixed_signs {
                "composite-five-family-mixed-pq2".to_owned()
            } else {
                "composite-five-family-unit-pq2".to_owned()
            },
        }
    }

    fn build_composite_five_family_adapter(
        base: &bonsai_prism_runtime::model::Model,
    ) -> Result<bonsai_prism_runtime::model::lora::MultiRankAdapter> {
        use std::collections::BTreeMap;

        use bonsai_gguf::MetadataValue;
        use bonsai_prism_runtime::model::{
            Model,
            lora::{MultiRankAdapter, MultiRankPolicy},
        };

        let f16_bytes = |vals: &[f32]| -> TensorBytes {
            vals.iter()
                .flat_map(|v| {
                    // Exact binary16 encoding for small dyadic fractions used below.
                    let sign = u16::from(v.is_sign_negative()) << 15;
                    let bits = match v.abs().to_bits() {
                        0 => 0,
                        0x3E80_0000 => 0x3400, // 0.25
                        0x3E00_0000 => 0x3000, // 0.125
                        0x3D80_0000 => 0x2C00, // 0.0625
                        _ => 0x2800,           // 0.03125
                    };
                    (sign | bits).to_le_bytes()
                })
                .collect::<Vec<_>>()
                .into()
        };
        let mut tensors = BTreeMap::new();
        for (idx, (target, in_f, out_f, rank)) in [
            ("blk.0.ffn_down.weight", 128_usize, 128_usize, 2_usize),
            ("blk.2.ffn_down.weight", 128, 128, 3),
            ("blk.3.ffn_down.weight", 128, 128, 2),
            ("blk.3.attn_q.weight", 128, 256, 3),
            ("blk.3.attn_k.weight", 128, 128, 2),
            ("blk.3.attn_v.weight", 128, 128, 4),
            ("blk.3.attn_output.weight", 128, 128, 3),
        ]
        .into_iter()
        .enumerate()
        {
            let a_vals: Vec<f32> = (0..in_f * rank)
                .map(|i| match (i + idx) % 4 {
                    0 => 0.125,
                    1 => -0.0625,
                    2 => 0.03125,
                    _ => -0.125,
                })
                .collect();
            let b_vals: Vec<f32> = (0..rank * out_f)
                .map(|i| match (i + idx) % 4 {
                    0 => 0.25,
                    1 => -0.125,
                    2 => 0.0625,
                    _ => -0.03125,
                })
                .collect();
            tensors.insert(
                format!("{target}.lora_a"),
                Tensor {
                    name: format!("{target}.lora_a"),
                    dimensions: vec![in_f, rank],
                    kind: 1,
                    data: f16_bytes(&a_vals),
                },
            );
            tensors.insert(
                format!("{target}.lora_b"),
                Tensor {
                    name: format!("{target}.lora_b"),
                    dimensions: vec![rank, out_f],
                    kind: 1,
                    data: f16_bytes(&b_vals),
                },
            );
        }
        let mr = Model {
            metadata: BTreeMap::from([
                ("general.architecture".into(), MetadataValue::from("qwen35")),
                ("general.type".into(), MetadataValue::from("adapter")),
                ("adapter.type".into(), MetadataValue::from("lora")),
                ("adapter.lora.alpha".into(), MetadataValue::from(4.0_f32)),
                ("adapter.lora_alpha".into(), MetadataValue::from(4.0_f32)),
            ]),
            tensors,
            identity: "c".repeat(64),
        };
        MultiRankAdapter::from_model(base, &mr, MultiRankPolicy::NpuFriendly)
    }

    type CompositeStateBits = Vec<(usize, bonsai_prism_runtime::graph::StateComponent, Vec<u32>)>;

    fn snapshot_composite_state_bits(
        graph: &bonsai_prism_runtime::graph::Qwen35,
    ) -> Result<CompositeStateBits> {
        let mut rows = Vec::new();
        graph.visit_state(&mut |layer, component, values| {
            rows.push((
                layer,
                component,
                values.iter().map(|v| v.to_bits()).collect(),
            ));
            Ok(())
        })?;
        Ok(rows)
    }

    struct CompositeEvalOutcome {
        logits: Vec<f32>,
        state: CompositeStateBits,
        chain: u64,
        swiglu: u64,
        npu_count: usize,
        device_gpu_count: usize,
    }

    fn run_composite_five_family_eval(
        het_plan: &HeterogeneousPlacementPlan,
        adapter: &bonsai_prism_runtime::model::lora::MultiRankAdapter,
        mixed_signs: bool,
        scale_opt: Option<f32>,
        use_composite: bool,
    ) -> Result<CompositeEvalOutcome> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use bonsai_prism_runtime::{
            Decoder as _,
            graph::{KvCachePolicy, Qwen35},
            kernels::MatvecBackend,
        };

        let mut graph = Qwen35::with_adapters_and_kv(
            build_composite_five_family_model(mixed_signs),
            32,
            64 * 1024 * 1024,
            MatvecBackend::Scalar,
            scale_opt.map(|s| (adapter.clone(), s)),
            KvCachePolicy::F16,
        )?;
        let npu_calls = Arc::new(AtomicUsize::new(0));
        let gpu_calls = Arc::new(AtomicUsize::new(0));
        if use_composite {
            let exec = OwnedCompositeProjectionExecutor::new(
                het_plan,
                CpuMathPartitionExecutor {
                    id: "composite-test-npu",
                    calls: Arc::clone(&npu_calls),
                },
                CpuMathPartitionExecutor {
                    id: "composite-test-gpu",
                    calls: Arc::clone(&gpu_calls),
                },
            )?;
            graph.set_projection_executor(Some(Box::new(exec)));
        }
        graph.ingest(0)?;
        graph.ingest(1)?;
        let logits = graph.evaluate(2)?;
        let state = snapshot_composite_state_bits(&graph)?;
        let fusions = graph.fusion_statistics();
        Ok(CompositeEvalOutcome {
            logits,
            state,
            chain: fusions.external_ffn_chain.completed,
            swiglu: fusions.external_ffn_swiglu.completed,
            npu_count: npu_calls.load(Ordering::Relaxed),
            device_gpu_count: gpu_calls.load(Ordering::Relaxed),
        })
    }

    fn verify_composite_five_family_case(
        mixed_signs: bool,
        expected_zero: (u64, u64),
        expected_active: (u64, u64),
    ) -> Result<()> {
        use std::sync::atomic::AtomicUsize;

        use bonsai_prism_runtime::{
            Decoder as _,
            graph::{KvCachePolicy, Qwen35},
            kernels::MatvecBackend,
        };

        let het_plan =
            crate::plan_three_processor_placement(4, 2, 2, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let base_model = build_composite_five_family_model(mixed_signs);
        let adapter = build_composite_five_family_adapter(&base_model)?;
        assert!(!adapter.has_target("blk.1.ffn_down.weight"));

        let absent = run_composite_five_family_eval(&het_plan, &adapter, mixed_signs, None, false)?;
        let zero =
            run_composite_five_family_eval(&het_plan, &adapter, mixed_signs, Some(0.0), true)?;
        assert_eq!((zero.chain, zero.swiglu), expected_zero);
        assert!(zero.npu_count > 0 && zero.device_gpu_count > 0);
        assert_eq!(
            zero.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            absent
                .logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(zero.state, absent.state);

        let active_cpu =
            run_composite_five_family_eval(&het_plan, &adapter, mixed_signs, Some(1.0), false)?;
        let active_comp =
            run_composite_five_family_eval(&het_plan, &adapter, mixed_signs, Some(1.0), true)?;
        assert_eq!((active_comp.chain, active_comp.swiglu), expected_active);
        assert!(active_comp.npu_count > 0 && active_comp.device_gpu_count > 0);
        assert_eq!(
            active_comp
                .logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            active_cpu
                .logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(active_comp.state, active_cpu.state);

        let make_rollback_graph = || -> Result<Qwen35> {
            let mut graph = Qwen35::with_adapters_and_kv(
                build_composite_five_family_model(mixed_signs),
                32,
                64 * 1024 * 1024,
                MatvecBackend::Scalar,
                Some((adapter.clone(), 1.0)),
                KvCachePolicy::F16,
            )?;
            let exec = OwnedCompositeProjectionExecutor::new(
                &het_plan,
                CpuMathPartitionExecutor {
                    id: "composite-rollback-npu",
                    calls: Arc::new(AtomicUsize::new(0)),
                },
                CpuMathPartitionExecutor {
                    id: "composite-rollback-gpu",
                    calls: Arc::new(AtomicUsize::new(0)),
                },
            )?;
            graph.set_projection_executor(Some(Box::new(exec)));
            Ok(graph)
        };
        let mut rollback = make_rollback_graph()?;
        rollback.ingest(0)?;
        let checkpoint = rollback.checkpoint()?;
        let _provisional = rollback.evaluate(1)?;
        rollback.restore(&checkpoint)?;
        let restored_logits = rollback.evaluate(2)?;
        let restored_state = snapshot_composite_state_bits(&rollback)?;

        let mut fresh = make_rollback_graph()?;
        fresh.ingest(0)?;
        let fresh_logits = fresh.evaluate(2)?;
        let fresh_state = snapshot_composite_state_bits(&fresh)?;
        assert_eq!(
            restored_logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            fresh_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(restored_state, fresh_state);
        Ok(())
    }

    #[test]
    fn composite_routes_five_family_hadamard_multi_rank_ffn_chain_and_swiglu() -> Result<()> {
        verify_composite_five_family_case(false, (10, 0), (3, 7))?;
        verify_composite_five_family_case(true, (0, 10), (0, 10))
    }

    struct Ptq1ParityGpuMock {
        id: &'static str,
        calls: usize,
    }

    impl Ptq1ParityGpuMock {
        fn supports_matrix(tensor: &Tensor) -> bool {
            let Some(&cols) = tensor.dimensions.first() else {
                return false;
            };
            match tensor.kind {
                142 => cols > 0 && cols.is_multiple_of(256),
                143 => cols > 0 && cols.is_multiple_of(128),
                _ => false,
            }
        }
    }

    impl Pq2ProjectionExecutor for Ptq1ParityGpuMock {
        fn identity(&self) -> &str {
            self.id
        }

        fn supports(&self, tensor: &Tensor) -> bool {
            tensor.kind == 142 && Self::supports_matrix(tensor)
        }

        fn project(
            &mut self,
            _tensor: &Tensor,
            _activation: &[Q8KBlock],
            _fused: bool,
            _output: &mut Vec<f32>,
        ) -> Result<()> {
            Err(invalid("unused Q8K path"))
        }

        fn supports_f32(&self, tensor: &Tensor) -> bool {
            Self::supports_matrix(tensor)
        }

        fn supports_f32_group(&self, tensors: &[&Tensor]) -> bool {
            let Some(first) = tensors.first() else {
                return false;
            };
            let Some(&cols) = first.dimensions.first() else {
                return false;
            };
            tensors.iter().all(|t| {
                Self::supports_matrix(t)
                    && t.kind == first.kind
                    && t.dimensions.first().copied() == Some(cols)
            })
        }

        fn project_f32(
            &mut self,
            tensor: &Tensor,
            _activation: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.calls += 1;
            output.resize(tensor.dimensions[1], 1.5);
            Ok(())
        }

        fn project_f32_group(
            &mut self,
            tensors: &[&Tensor],
            _activation: &[f32],
            _pinned: bool,
            outputs: &mut [&mut Vec<f32>],
        ) -> Result<()> {
            self.calls += tensors.len();
            for (tensor, out) in tensors.iter().zip(outputs.iter_mut()) {
                out.resize(tensor.dimensions[1], 2.5);
            }
            Ok(())
        }

        fn supports_f32_ffn_swiglu(&self, gate: &Tensor, up: &Tensor) -> bool {
            Self::supports_matrix(gate)
                && Self::supports_matrix(up)
                && gate.kind == up.kind
                && gate.dimensions == up.dimensions
        }

        fn project_f32_ffn_swiglu(
            &mut self,
            gate: &Tensor,
            _up: &Tensor,
            _activation: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.calls += 1;
            output.resize(gate.dimensions[1], 3.5);
            Ok(())
        }

        fn supports_f32_ffn_chain(&self, [gate, up, down]: [&Tensor; 3]) -> bool {
            Self::supports_matrix(gate)
                && Self::supports_matrix(up)
                && Self::supports_matrix(down)
                && gate.kind == up.kind
                && gate.kind == down.kind
                && gate.dimensions == up.dimensions
                && down.dimensions == vec![gate.dimensions[1], gate.dimensions[0]]
        }

        fn project_f32_ffn_chain(
            &mut self,
            [gate, _, _]: [&Tensor; 3],
            _activation: &[f32],
            _residual: Option<&[f32]>,
            _hadamard_block_size: Option<u32>,
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<()> {
            self.calls += 1;
            output.resize(gate.dimensions[0], 4.5);
            Ok(())
        }

        fn supports_f32_ffn_chain_lora(&self, tensors: [&Tensor; 3]) -> bool {
            self.supports_f32_ffn_chain(tensors)
        }

        fn project_f32_ffn_chain_lora(
            &mut self,
            [gate, _, _]: [&Tensor; 3],
            _activation: &[f32],
            _residual: Option<&[f32]>,
            _hadamard_block_size: Option<u32>,
            _lora_a: &[f32],
            _pinned: bool,
            output: &mut Vec<f32>,
        ) -> Result<f32> {
            self.calls += 1;
            output.resize(gate.dimensions[0], 5.5);
            Ok(0.75)
        }
    }

    #[test]
    fn composite_routes_ptq1_overflow_group_swiglu_and_ffn_chain_to_gpu_child() -> Result<()> {
        let plan =
            crate::plan_three_processor_placement(4, 2, 2, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let mut npu = MockExecutor {
            id: "npu-ptq1-prefix",
            capacity: Some(64),
            fail_on: None,
            tile_tokens: false,
            calls: 0,
        };
        let mut gpu = Ptq1ParityGpuMock {
            id: "adreno-vulkan-ptq1-child",
            calls: 0,
        };
        let mut composite = CompositeProjectionExecutor::new(&plan, &mut npu, &mut gpu)?;

        let q = tensor_with_dims("blk.2.attn_q.weight", 143, 128, 64);
        let k = tensor_with_dims("blk.2.attn_k.weight", 143, 128, 32);
        let v = tensor_with_dims("blk.2.attn_v.weight", 143, 128, 32);
        let pq2_256 = tensor_with_dims("blk.2.attn_q.weight", 142, 256, 64);
        let ptq1_256 = tensor_with_dims("blk.2.attn_k.weight", 143, 256, 32);

        assert!(composite.supports_f32(&q));
        assert!(composite.supports_f32_group(&[&q, &k, &v]));
        assert!(!composite.supports_f32_group(&[&pq2_256, &ptq1_256]));

        let gate = tensor_with_dims("blk.3.ffn_gate.weight", 143, 128, 256);
        let up = tensor_with_dims("blk.3.ffn_up.weight", 143, 128, 256);
        let down = tensor_with_dims("blk.3.ffn_down.weight", 143, 256, 128);
        let pq2_up = tensor_with_dims("blk.3.ffn_up.weight", 142, 256, 256);
        let ptq1_gate_256 = tensor_with_dims("blk.3.ffn_gate.weight", 143, 256, 256);
        assert!(composite.supports_f32_ffn_swiglu(&gate, &up));
        assert!(!composite.supports_f32_ffn_swiglu(&ptq1_gate_256, &pq2_up));
        assert!(composite.supports_f32_ffn_chain([&gate, &up, &down]));
        assert!(composite.supports_f32_ffn_chain_lora([&gate, &up, &down]));
        assert!(!composite.supports_f32_ffn_chain([&ptq1_gate_256, &pq2_up, &down]));

        let (mut out_q, mut out_k, mut out_v) = (Vec::new(), Vec::new(), Vec::new());
        composite.project_f32_group(
            &[&q, &k, &v],
            &vec![1.0_f32; 128],
            true,
            &mut [&mut out_q, &mut out_k, &mut out_v],
        )?;
        assert_eq!(out_q.len(), 64);
        assert_eq!(out_k.len(), 32);
        assert_eq!(out_v.len(), 32);

        let mut swiglu_out = Vec::new();
        composite.project_f32_ffn_swiglu(&gate, &up, &vec![1.0_f32; 128], true, &mut swiglu_out)?;
        assert_eq!(swiglu_out, vec![3.5; 256]);

        let mut chain_out = Vec::new();
        composite.project_f32_ffn_chain(
            [&gate, &up, &down],
            &vec![1.0_f32; 128],
            Some(&vec![0.5_f32; 128]),
            Some(256),
            true,
            &mut chain_out,
        )?;
        assert_eq!(chain_out, vec![4.5; 128]);

        let lora_scalar = composite.project_f32_ffn_chain_lora(
            [&gate, &up, &down],
            &vec![1.0_f32; 128],
            None,
            Some(256),
            &vec![1.0_f32; 256],
            true,
            &mut chain_out,
        )?;
        assert!((lora_scalar - 0.75).abs() <= 1e-6);
        assert_eq!(chain_out, vec![5.5; 128]);
        assert_eq!(composite.telemetry().gpu_projections, 11);
        assert_eq!(composite.telemetry().npu_projections, 0);
        Ok(())
    }

    fn overlap_completed_outcome(ticket: PrefillStageTicket) -> PrefillStageOutcome {
        PrefillStageOutcome::Completed {
            tokens: ticket.token_range().len(),
            layers: ticket.layer_range().len(),
            activation_bytes: ticket.activation_byte_range().len(),
        }
    }

    fn run_complete_overlap_generation(
        composite: &mut CompositeProjectionExecutor<'_>,
        admission: OverlapAdmission,
    ) -> Result<()> {
        composite.begin_overlapped_prefill(admission)?;
        assert_eq!(
            composite.overlapped_prefill_status(),
            Some(OverlapStatus::Running)
        );
        let [Some(p0), None] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing initial overlap prefix"));
        };
        assert_eq!(p0.bank(), 0);
        assert_eq!(p0.token_range(), 11..19);
        assert_eq!(p0.layer_range(), 0..27);
        assert!(composite.admit_overlap_wave().is_err());
        assert!(composite.finish_overlapped_prefill().is_err());
        composite.record_overlap_terminal(p0, overlap_completed_outcome(p0))?;

        let [Some(p1), Some(s0)] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing overlap wave 1"));
        };
        assert_ne!(p1.bank(), s0.bank());
        assert_eq!(p1.token_range(), 19..27);
        assert_eq!(s0.token_range(), 11..19);
        assert_eq!(s0.layer_range(), 27..64);
        composite.record_overlap_terminal(s0, overlap_completed_outcome(s0))?;
        composite.record_overlap_terminal(p1, overlap_completed_outcome(p1))?;

        let [Some(p2), Some(s1)] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing overlap wave 2"));
        };
        assert_ne!(p2.bank(), s1.bank());
        assert_eq!(p2.token_range(), 27..30);
        assert_eq!(s1.token_range(), 19..27);
        composite.record_overlap_terminal(p2, overlap_completed_outcome(p2))?;
        composite.record_overlap_terminal(s1, overlap_completed_outcome(s1))?;

        let [None, Some(s2)] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing final overlap suffix"));
        };
        assert_eq!(s2.token_range(), 27..30);
        composite.record_overlap_terminal(s2, overlap_completed_outcome(s2))?;
        assert_eq!(
            composite.overlapped_prefill_status(),
            Some(OverlapStatus::Complete)
        );
        assert_eq!(
            composite.overlapped_prefill_completed_stages(),
            Some([3, 3])
        );
        assert!(composite.cancel_overlapped_prefill().is_err());
        assert_eq!(
            composite.finish_overlapped_prefill()?,
            OverlapStatus::Complete
        );
        assert!(composite.overlapped_prefill_status().is_none());
        Ok(())
    }

    fn make_overlap_mock(id: &'static str) -> MockExecutor {
        MockExecutor {
            id,
            capacity: Some(128),
            fail_on: None,
            tile_tokens: true,
            calls: 0,
        }
    }

    #[test]
    fn composite_overlapped_prefill_two_bank_leases_and_cancel_drain() -> Result<()> {
        let plan =
            plan_x1_v73_three_processor_placement(64, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let mut npu = make_overlap_mock("npu-overlap");
        let mut gpu = make_overlap_mock("gpu-overlap");
        let mut composite = CompositeProjectionExecutor::new(&plan, &mut npu, &mut gpu)?;
        let base_admission = OverlapAdmission {
            generation: 1,
            total_layers: 64,
            npu_layers: 27,
            origin: 11,
            prompt_tokens: 19,
            tile_tokens: 8,
            hidden_width: 5120,
            activation_budget_bytes: 327_680,
        };

        assert!(
            composite
                .begin_overlapped_prefill(OverlapAdmission {
                    total_layers: 63,
                    ..base_admission
                })
                .is_err()
        );
        assert!(
            composite
                .begin_overlapped_prefill(OverlapAdmission {
                    generation: 0,
                    ..base_admission
                })
                .is_err()
        );
        run_complete_overlap_generation(&mut composite, base_admission)?;

        // Generation binding rejects reuse of generation <= 1.
        assert!(composite.begin_overlapped_prefill(base_admission).is_err());

        // Generation 2: cancel mid-wave and enforce mandatory terminal drain before reuse.
        let gen2 = OverlapAdmission {
            generation: 2,
            ..base_admission
        };
        composite.begin_overlapped_prefill(gen2)?;
        let [Some(gen2_prefix0), None] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing gen2 initial prefix"));
        };
        composite.record_overlap_terminal(gen2_prefix0, overlap_completed_outcome(gen2_prefix0))?;
        let [Some(gen2_prefix1), Some(gen2_suffix0)] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing gen2 overlap wave"));
        };
        assert_eq!(
            composite.cancel_overlapped_prefill()?,
            OverlapStatus::Draining
        );
        assert!(composite.admit_overlap_wave().is_err());
        assert!(composite.finish_overlapped_prefill().is_err());
        composite.record_overlap_terminal(gen2_prefix1, overlap_completed_outcome(gen2_prefix1))?;
        assert!(composite.finish_overlapped_prefill().is_err());
        composite.record_overlap_terminal(gen2_suffix0, overlap_completed_outcome(gen2_suffix0))?;
        assert_eq!(
            composite.finish_overlapped_prefill()?,
            OverlapStatus::Cancelled
        );
        assert!(!composite.telemetry().faulted);

        // Generation 3: reuse after clean drain, then inject stage failure and drain to Failed.
        composite.begin_overlapped_prefill(OverlapAdmission {
            generation: 3,
            ..base_admission
        })?;
        let [Some(gen3_prefix0), None] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing gen3 initial prefix"));
        };
        composite.record_overlap_terminal(gen3_prefix0, overlap_completed_outcome(gen3_prefix0))?;
        let [Some(gen3_prefix1), Some(gen3_suffix0)] = composite.admit_overlap_wave()? else {
            return Err(invalid("missing gen3 overlap wave"));
        };
        composite.record_overlap_terminal(gen3_prefix1, PrefillStageOutcome::Failed)?;
        assert!(composite.telemetry().faulted);
        assert_eq!(
            composite.overlapped_prefill_status(),
            Some(OverlapStatus::Draining)
        );
        assert!(composite.finish_overlapped_prefill().is_err());
        composite.record_overlap_terminal(gen3_suffix0, overlap_completed_outcome(gen3_suffix0))?;
        assert_eq!(
            composite.finish_overlapped_prefill()?,
            OverlapStatus::Failed
        );
        assert!(
            composite
                .begin_overlapped_prefill(OverlapAdmission {
                    generation: 4,
                    ..base_admission
                })
                .is_err()
        );
        Ok(())
    }

    struct CompositeMultiLoraSubmitter {
        registry: hexagon_native_rpc::NativeQ2WeightRegistry,
    }

    impl CompositeMultiLoraSubmitter {
        fn new(capacity: usize) -> Result<Self> {
            Ok(Self {
                registry: hexagon_native_rpc::NativeQ2WeightRegistry::new(capacity)
                    .map_err(|_| invalid("registry"))?,
            })
        }
    }

    impl hexagon_native_rpc::NativeQ2Submitter for CompositeMultiLoraSubmitter {
        fn residency_capacity_bytes(&self) -> usize {
            self.registry.remaining_bytes()
        }

        fn prepare_weights(
            &mut self,
            columns: usize,
            rows: usize,
            weights: &[u8],
        ) -> std::result::Result<
            Option<hexagon_native_rpc::NativeQ2WeightHandle>,
            hexagon_native_rpc::Error,
        > {
            self.registry.prepare(columns, rows, weights)
        }

        fn submit(
            &mut self,
            _columns: usize,
            _rows: usize,
            _weights: &[u8],
            _activation: &[f32],
            _output: &mut [f32],
        ) -> std::result::Result<(), hexagon_native_rpc::Error> {
            Err(hexagon_native_rpc::Error::Contract)
        }

        fn supports_ffn_chain_multi_lora(&self, max_rank: usize) -> bool {
            (1..=16).contains(&max_rank)
        }

        fn submit_resident_ffn_chain_multi_lora(
            &mut self,
            handles: [&hexagon_native_rpc::NativeQ2WeightHandle; 3],
            activation: &[f32],
            _residual: Option<&[f32]>,
            _hadamard_block_size: Option<u32>,
            lora_a_rows: &[&[f32]],
            lora_dots: &mut [f32],
            output: &mut [f32],
        ) -> std::result::Result<(), hexagon_native_rpc::Error> {
            for &handle in &handles {
                let _ = self.registry.range(handle)?;
            }
            let act_sum: f32 = activation.iter().sum();
            for (row, dst) in lora_a_rows.iter().zip(lora_dots.iter_mut()) {
                *dst = row.iter().sum::<f32>() * act_sum;
            }
            output.fill(act_sum);
            Ok(())
        }
    }

    #[test]
    fn composite_routes_native_q2_multi_rank_lora_ffn_chain() -> Result<()> {
        let het_plan =
            crate::plan_three_processor_placement(4, 2, 2, 4, AcceleratorTarget::AdrenoGpuVulkan)?;
        let limits = hexagon_native_rpc::NativeQ2ProjectionLimits::new(
            256,
            256,
            32,
            std::time::Duration::from_secs(4),
        )
        .map_err(|_| invalid("limits"))?
        .with_resident_weights(65_536)
        .map_err(|_| invalid("residency"))?;
        let npu = crate::NativeQ2Executor::new(
            CompositeMultiLoraSubmitter::new(65_536)?,
            limits,
            1024 * 1024,
        )
        .with_resident_weights(4096)?;
        let gpu = MockExecutor {
            id: "adreno-multi-lora-overflow",
            capacity: Some(64),
            fail_on: None,
            tile_tokens: true,
            calls: 0,
        };
        let mut owned = OwnedCompositeProjectionExecutor::new(&het_plan, npu, gpu)?;

        let npu_gate = tensor_with_dims("blk.0.ffn_gate.weight", 142, 128, 256);
        let npu_up = tensor_with_dims("blk.0.ffn_up.weight", 143, 128, 256);
        let npu_down = tensor_with_dims("blk.0.ffn_down.weight", 142, 256, 128);
        let gpu_gate = tensor_with_dims("blk.2.ffn_gate.weight", 142, 128, 256);
        let gpu_up = tensor_with_dims("blk.2.ffn_up.weight", 143, 128, 256);
        let gpu_down = tensor_with_dims("blk.2.ffn_down.weight", 142, 256, 128);

        assert!(owned.supports_f32_ffn_chain_multi_lora([&npu_gate, &npu_up, &npu_down], 8));
        assert!(!owned.supports_f32_ffn_chain_multi_lora([&npu_gate, &npu_up, &npu_down], 0));
        assert!(!owned.supports_f32_ffn_chain_multi_lora([&npu_gate, &npu_up, &npu_down], 17));
        assert!(!owned.supports_f32_ffn_chain_multi_lora([&gpu_gate, &gpu_up, &gpu_down], 8));

        let activation = vec![0.5_f32; 128];
        let rows: Vec<Vec<f32>> = (0..8_usize)
            .map(|r| vec![f32::from(u8::try_from(r + 1).unwrap_or(1)) * 0.125; 256])
            .collect();
        let row_refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let mut lora_dots = Vec::new();
        let mut output = Vec::new();
        owned.project_f32_ffn_chain_multi_lora(
            [&npu_gate, &npu_up, &npu_down],
            &activation,
            None,
            Some(64),
            &row_refs,
            &mut lora_dots,
            &mut output,
        )?;
        assert_eq!(lora_dots.len(), 8);
        assert_eq!(output, vec![64.0_f32; 128]);
        assert_eq!(owned.telemetry().npu_projections, 3);
        assert!(!owned.telemetry().faulted);

        // Verify trait-object dispatch through Pq2ProjectionExecutor reaches NativeQ2Executor.
        let as_trait: &mut dyn Pq2ProjectionExecutor = &mut owned;
        assert!(as_trait.supports_f32_ffn_chain_multi_lora([&npu_gate, &npu_up, &npu_down], 8));
        assert!(!as_trait.supports_f32_ffn_chain_multi_lora([&gpu_gate, &gpu_up, &gpu_down], 8));
        as_trait.project_f32_ffn_chain_multi_lora(
            [&npu_gate, &npu_up, &npu_down],
            &activation,
            None,
            Some(64),
            &row_refs,
            true,
            &mut lora_dots,
            &mut output,
        )?;
        assert_eq!(lora_dots.len(), 8);
        assert_eq!(output, vec![64.0_f32; 128]);
        assert_eq!(owned.telemetry().npu_projections, 6);

        let mut bad_rows = rows.clone();
        bad_rows[7][3] = f32::NAN;
        let bad_refs: Vec<&[f32]> = bad_rows.iter().map(Vec::as_slice).collect();
        assert!(
            owned
                .project_f32_ffn_chain_multi_lora(
                    [&npu_gate, &npu_up, &npu_down],
                    &activation,
                    None,
                    None,
                    &bad_refs,
                    &mut lora_dots,
                    &mut output,
                )
                .is_err()
        );
        let empty: [f32; 0] = [];
        assert_eq!(lora_dots, empty);
        assert_eq!(output, empty);
        assert!(owned.telemetry().faulted);
        assert!(!owned.supports_f32_ffn_chain_multi_lora([&npu_gate, &npu_up, &npu_down], 8));
        Ok(())
    }
}
