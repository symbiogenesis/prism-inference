//! Fixed request metadata for diagnosing prefill and generation failures.

use bonsai_prism_runtime::runtime::{
    GenerationPhase, GenerationTimings, PhaseTiming, PrefixCapturePhase,
};
use std::{
    io::{self, Write},
    time::Duration,
};

#[derive(Clone, Copy)]
pub(super) struct CompositeProjectionCounts {
    pub npu: u64,
    pub gpu: u64,
    pub faulted: bool,
    #[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
    pub serial_prefill: Option<bonsai_hexagon_runtime::SerialPrefillTelemetry>,
}

impl CompositeProjectionCounts {
    pub(super) fn completed_since(self, start: Self) -> Option<Self> {
        Some(Self {
            npu: self.npu.checked_sub(start.npu)?,
            gpu: self.gpu.checked_sub(start.gpu)?,
            faulted: self.faulted,
            #[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
            serial_prefill: self.serial_prefill,
        })
    }
}

pub(super) enum ProjectionCounts {
    Composite(CompositeProjectionCounts),
    #[cfg(windows)]
    // Counts tracked graph batches. Utility/drain submissions are excluded and
    // a failed batch sequence can contain additional uncounted submissions.
    VulkanGraph {
        submissions: u64,
        execution: bonsai_adreno_vulkan::VulkanExecutionTimings,
    },
}

pub(super) fn write_generation(
    writer: &mut (impl Write + ?Sized),
    succeeded: bool,
    elapsed: Duration,
    prompt_tokens: usize,
    first_text: Option<Duration>,
    timings: Option<&GenerationTimings>,
    projections: Option<&ProjectionCounts>,
) -> io::Result<()> {
    let result = if succeeded { "ok" } else { "failed" };
    write!(
        writer,
        "private-inference-generation result={result} elapsedMicros={} promptTokens={prompt_tokens} firstTextMicros=",
        elapsed.as_micros()
    )?;
    write_optional(writer, first_text.map(|duration| duration.as_micros()))?;
    if let Some(timings) = timings {
        write!(
            writer,
            " runtime=measured entered={} runtimeSucceeded={} runtimeMicros={} reusedTokens=",
            timings.entered,
            timings.succeeded,
            timings.total.as_micros()
        )?;
        write_optional(writer, timings.reused_tokens)?;
        write!(writer, " committedGeneratedTokens=")?;
        write_optional(writer, timings.committed_generated_tokens)?;
        let baseline = GenerationPhase::ALL
            .into_iter()
            .map(|phase| (phase.name(), timings.phase(phase)));
        let captures = PrefixCapturePhase::ALL
            .into_iter()
            .map(|phase| (phase.name(), timings.prefix_capture(phase)));
        for (name, timing) in baseline.chain(captures) {
            if timing.attempted_calls != 0 {
                write_phase(writer, name, timing)?;
            }
        }
    } else {
        write!(writer, " runtime=unavailable-cpu-speculation")?;
    }
    match projections {
        Some(ProjectionCounts::Composite(projections)) => {
            write!(
                writer,
                " compositeNpuCompletedProjections={} compositeGpuCompletedProjections={} compositeFaulted={}",
                projections.npu, projections.gpu, projections.faulted
            )?;
            #[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
            if let Some(prefill) = projections.serial_prefill {
                write!(
                    writer,
                    " compositePrefillGeneration={} compositePrefillHandoffs={} compositePrefillCompletedTiles={} compositePrefillCompletedTokens={} compositePrefillAbortedTiles={} compositePrefillPrefixMicros={} compositePrefillSuffixMicros={}",
                    prefill.generation,
                    prefill.handoffs,
                    prefill.completed_tiles,
                    prefill.completed_tokens,
                    prefill.aborted_tiles,
                    prefill.prefix_elapsed.as_micros(),
                    prefill.suffix_elapsed.as_micros()
                )?;
            }
        }
        #[cfg(windows)]
        Some(ProjectionCounts::VulkanGraph {
            submissions,
            execution,
        }) => write!(
            writer,
            " vulkanTrackedGraphSubmissions={submissions} vulkanCommandRecordMicros={} vulkanQueueSubmitMicros={} vulkanFenceWaitMicros={} vulkanMappedTransferMicros={}",
            execution.command_recording.as_micros(),
            execution.queue_submit.as_micros(),
            execution.fence_wait.as_micros(),
            execution.mapped_transfer.as_micros(),
        )?,
        None => {}
    }
    writeln!(writer)
}

fn write_optional(
    writer: &mut (impl Write + ?Sized),
    value: Option<impl std::fmt::Display>,
) -> io::Result<()> {
    if let Some(value) = value {
        write!(writer, "{value}")
    } else {
        write!(writer, "unknown")
    }
}

fn write_phase(
    writer: &mut (impl Write + ?Sized),
    name: &str,
    timing: &PhaseTiming,
) -> io::Result<()> {
    write!(
        writer,
        " {name}Micros={} {name}Calls={}/{} {name}Tokens={}/{} {name}PartialUnknown={}",
        timing.elapsed.as_micros(),
        timing.attempted_calls,
        timing.completed_calls,
        timing.attempted_tokens,
        timing.completed_tokens_lower_bound,
        timing.partial_progress_unknown
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_failure_preserves_unknown_counts_and_failed_phase_progress() -> io::Result<()> {
        let mut bytes = Vec::new();
        write_generation(
            &mut bytes,
            false,
            Duration::from_millis(600),
            2048,
            None,
            Some(&GenerationTimings::default()),
            None,
        )?;
        let summary = String::from_utf8(bytes).map_err(io::Error::other)?;
        assert_eq!(
            summary,
            "private-inference-generation result=failed elapsedMicros=600000 promptTokens=2048 firstTextMicros=unknown runtime=measured entered=false runtimeSucceeded=false runtimeMicros=0 reusedTokens=unknown committedGeneratedTokens=unknown\n"
        );
        let mut bytes = Vec::new();
        let timing = PhaseTiming {
            elapsed: Duration::from_millis(599),
            attempted_calls: 2,
            completed_calls: 1,
            attempted_tokens: 128,
            completed_tokens_lower_bound: 64,
            partial_progress_unknown: true,
        };
        write_phase(
            &mut bytes,
            GenerationPhase::PrefillIngestion.name(),
            &timing,
        )?;
        assert_eq!(
            String::from_utf8(bytes).map_err(io::Error::other)?,
            " prefill-ingestionMicros=599000 prefill-ingestionCalls=2/1 prefill-ingestionTokens=128/64 prefill-ingestionPartialUnknown=true"
        );
        Ok(())
    }

    #[test]
    fn speculation_reports_unavailable_attribution_without_inventing_runtime_counts()
    -> io::Result<()> {
        let mut bytes = Vec::new();
        write_generation(
            &mut bytes,
            true,
            Duration::from_millis(5),
            100,
            Some(Duration::from_millis(2)),
            None,
            None,
        )?;
        assert_eq!(
            String::from_utf8(bytes).map_err(io::Error::other)?,
            "private-inference-generation result=ok elapsedMicros=5000 promptTokens=100 firstTextMicros=2000 runtime=unavailable-cpu-speculation\n"
        );
        Ok(())
    }

    #[test]
    fn generation_records_completed_composite_projections_after_a_failure() -> io::Result<()> {
        let start = CompositeProjectionCounts {
            npu: 103,
            gpu: 201,
            faulted: false,
            #[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
            serial_prefill: None,
        };
        let end = CompositeProjectionCounts {
            npu: 116,
            gpu: 201,
            faulted: true,
            #[cfg(all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"))]
            serial_prefill: None,
        };
        let mut bytes = Vec::new();
        write_generation(
            &mut bytes,
            false,
            Duration::from_millis(6),
            100,
            None,
            None,
            end.completed_since(start)
                .map(ProjectionCounts::Composite)
                .as_ref(),
        )?;
        let summary = String::from_utf8(bytes).map_err(io::Error::other)?;
        assert_eq!(
            summary,
            "private-inference-generation result=failed elapsedMicros=6000 promptTokens=100 firstTextMicros=unknown runtime=unavailable-cpu-speculation compositeNpuCompletedProjections=13 compositeGpuCompletedProjections=0 compositeFaulted=true\n"
        );
        assert!(start.completed_since(end).is_none());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn vulkan_generation_records_submission_and_phase_timings_on_failure() -> io::Result<()> {
        let mut bytes = Vec::new();
        write_generation(
            &mut bytes,
            false,
            Duration::from_millis(6),
            100,
            None,
            Some(&GenerationTimings::default()),
            Some(&ProjectionCounts::VulkanGraph {
                submissions: 3,
                execution: bonsai_adreno_vulkan::VulkanExecutionTimings {
                    command_recording: Duration::from_micros(41),
                    queue_submit: Duration::from_micros(19),
                    fence_wait: Duration::from_micros(1500),
                    mapped_transfer: Duration::from_micros(27),
                },
            }),
        )?;
        assert_eq!(
            String::from_utf8(bytes).map_err(io::Error::other)?,
            "private-inference-generation result=failed elapsedMicros=6000 promptTokens=100 firstTextMicros=unknown runtime=measured entered=false runtimeSucceeded=false runtimeMicros=0 reusedTokens=unknown committedGeneratedTokens=unknown vulkanTrackedGraphSubmissions=3 vulkanCommandRecordMicros=41 vulkanQueueSubmitMicros=19 vulkanFenceWaitMicros=1500 vulkanMappedTransferMicros=27\n"
        );
        Ok(())
    }
}
