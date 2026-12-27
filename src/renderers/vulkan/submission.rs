use std::collections::{HashMap, HashSet};

use ash::vk::{CommandBuffer, PipelineStageFlags, Semaphore};

use crate::renderers::{
    debug::{Debugger, Severity},
    vulkan::thread::CommandBatch,
};

/// Defines the queues that commands are submitted to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum QueueType {
    Transfer,
    Graphics,
    Compute,
}

/// Represents the command buffers that are submitted to a queue together.
pub(super) struct Submission {
    queue_type: QueueType,
    command_buffers: Vec<CommandBuffer>,
    wait_stages: Vec<PipelineStageFlags>,
    wait_semaphores: Vec<Semaphore>,
    signal_semaphores: Vec<Semaphore>,
}

impl Submission {
    /// Gets the queue the command buffers are submitted to.
    pub(super) fn queue_type(&self) -> QueueType {
        self.queue_type
    }

    /// Gets the command buffers to execute.
    pub(super) fn command_buffers(&self) -> &[CommandBuffer] {
        &self.command_buffers
    }

    /// Gets the pipeline stages that wait for each semaphore in `wait_semaphores`.
    pub(super) fn wait_stages(&self) -> &[PipelineStageFlags] {
        &self.wait_stages
    }

    /// Gets the semaphores to wait for before executing the command buffers.
    pub(super) fn wait_semaphores(&self) -> &[Semaphore] {
        &self.wait_semaphores
    }

    /// Gets the semaphores to signal after executing the command buffers.
    pub(super) fn signal_semaphores(&self) -> &[Semaphore] {
        &self.signal_semaphores
    }

    /// Makes the provided pipeline stages of the submission wait for the semaphore.
    pub(super) fn add_wait_semaphore(&mut self, semaphore: Semaphore, stage: PipelineStageFlags) {
        self.wait_semaphores.push(semaphore);
        self.wait_stages.push(stage);
    }

    /// Makes the submission signal the semaphore.
    pub(super) fn add_signal_semaphore(&mut self, semaphore: Semaphore) {
        self.signal_semaphores.push(semaphore);
    }
}

/// Creates the submissions of a frame from the command batches of each thread and queue, ordered
/// so that every semaphore is signaled by a submission before the one that waits for it.
///
/// `present_batch` is the graphics batch that presents the frame, which is added after all other
/// batches. If `transfer_first` is `true`, graphics batches are added after all transfer batches.
///
/// Waits that can never finish are ignored and logged as warnings. Signals without a wait are
/// skipped, since a signaled semaphore cannot be signaled again.
// TODO: If profiling shows this is a hot path, use a topological sort that visits each batch once.
pub(super) fn create_submissions(
    thread_batches: &[(QueueType, &[CommandBatch])],
    present_batch: &CommandBatch,
    transfer_first: bool,
    debugger: Option<&Debugger>,
) -> Vec<Submission> {
    let count_batches = |filter: fn(QueueType) -> bool| {
        thread_batches
            .iter()
            .filter(|(queue_type, _)| filter(*queue_type))
            .map(|(_, batches)| batches.len())
            .sum::<usize>()
    };
    let mut remaining = count_batches(|_| true);
    let mut remaining_transfers = count_batches(|queue_type| queue_type == QueueType::Transfer);
    let mut submissions = Vec::new();
    let mut semaphores = find_semaphores(thread_batches, present_batch, debugger);
    // The index of the next batch for each element of `thread_batches`.
    let mut positions = vec![0; thread_batches.len()];
    while remaining != 0 {
        let previous_remaining = remaining;
        for (position, &(queue_type, batches)) in positions.iter_mut().zip(thread_batches) {
            if transfer_first && queue_type == QueueType::Graphics && remaining_transfers != 0 {
                continue;
            }
            for batch in &batches[*position..] {
                if find_pending_wait(batch, &semaphores).is_some() {
                    break;
                }
                if batch.recorded {
                    add_batch(&mut submissions, queue_type, batch, &mut semaphores);
                }
                *position += 1;
                remaining -= 1;
                if queue_type == QueueType::Transfer {
                    remaining_transfers -= 1;
                }
            }
        }
        if remaining == previous_remaining {
            let Some(semaphore) = find_cyclic_wait(thread_batches, &positions, &semaphores) else {
                unreachable!();
            };
            let _ = semaphores.remove(&semaphore);
            if let Some(debugger) = debugger {
                debugger.log(
                    "Ignored a semaphore wait because it is cyclic.",
                    Severity::Warning,
                );
            }
        }
    }
    add_batch(
        &mut submissions,
        QueueType::Graphics,
        present_batch,
        &mut semaphores,
    );
    submissions
}

/// Finds the semaphores that are both signaled and waited for in the frame, mapped to whether they
/// are signaled by the submissions created so far.
fn find_semaphores(
    thread_batches: &[(QueueType, &[CommandBatch])],
    present_batch: &CommandBatch,
    debugger: Option<&Debugger>,
) -> HashMap<Semaphore, bool> {
    let batches = thread_batches
        .iter()
        .flat_map(|(_, batches)| *batches)
        .filter(|batch| batch.recorded);
    let mut semaphores = batches
        .clone()
        .flat_map(|batch| &batch.signal_semaphores)
        .map(|semaphore| (semaphore.semaphore, false))
        .collect::<HashMap<_, _>>();
    let wait_semaphores = batches
        .chain([present_batch])
        .flat_map(|batch| &batch.wait_semaphores)
        .map(|semaphore| semaphore.semaphore)
        .collect::<HashSet<_>>();
    if let Some(debugger) = debugger {
        for _ in wait_semaphores
            .iter()
            .filter(|semaphore| !semaphores.contains_key(semaphore))
        {
            debugger.log(
                "Ignored a semaphore wait because the semaphore is not signaled in the same frame.",
                Severity::Warning,
            );
        }
    }
    semaphores.retain(|semaphore, _| wait_semaphores.contains(semaphore));
    semaphores
}

/// Finds a semaphore the batch waits for that is not signaled yet.
fn find_pending_wait(
    batch: &CommandBatch,
    semaphores: &HashMap<Semaphore, bool>,
) -> Option<Semaphore> {
    batch
        .wait_semaphores
        .iter()
        .map(|semaphore| semaphore.semaphore)
        .find(|semaphore| semaphores.get(semaphore) == Some(&false))
}

/// Finds a semaphore whose wait is part of a cycle, when none of the next batches can be submitted.
fn find_cyclic_wait(
    thread_batches: &[(QueueType, &[CommandBatch])],
    positions: &[usize],
    semaphores: &HashMap<Semaphore, bool>,
) -> Option<Semaphore> {
    let remaining_batches = thread_batches
        .iter()
        .zip(positions)
        .map(|((queue_type, batches), position)| (*queue_type, &batches[*position..]))
        .filter(|(_, batches)| !batches.is_empty())
        .collect::<Vec<_>>();
    // Following what each batch waits for always ends up in the cycle, since every batch waits for
    // another one. Each step may be followed by one that waits for the transfer batches.
    let mut index = 0;
    let mut cyclic_semaphore = None;
    for _ in 0..remaining_batches.len() * 2 {
        let (_, batches) = remaining_batches[index];
        index = match find_pending_wait(&batches[0], semaphores) {
            Some(semaphore) => {
                cyclic_semaphore = Some(semaphore);
                remaining_batches.iter().position(|(_, batches)| {
                    batches.iter().any(|batch| {
                        batch.recorded
                            && batch
                                .signal_semaphores
                                .iter()
                                .any(|signal| signal.semaphore == semaphore)
                    })
                })?
            }
            None => remaining_batches
                .iter()
                .position(|(queue_type, _)| *queue_type == QueueType::Transfer)?,
        };
    }
    cyclic_semaphore
}

/// Adds the batch to the last submission of the queue, or to a new one if they must be separated by
/// a semaphore.
fn add_batch(
    submissions: &mut Vec<Submission>,
    queue_type: QueueType,
    batch: &CommandBatch,
    semaphores: &mut HashMap<Semaphore, bool>,
) {
    let wait_semaphores = batch
        .wait_semaphores
        .iter()
        .map(|semaphore| semaphore.semaphore)
        .filter(|semaphore| semaphores.contains_key(semaphore))
        .collect::<Vec<_>>();
    let mut signal_semaphores = batch
        .signal_semaphores
        .iter()
        .map(|semaphore| semaphore.semaphore)
        .filter(|semaphore| semaphores.contains_key(semaphore))
        .collect::<Vec<_>>();
    for semaphore in &signal_semaphores {
        let _ = semaphores.insert(*semaphore, true);
    }

    if wait_semaphores.is_empty()
        && let Some(submission) = submissions
            .iter_mut()
            .rfind(|submission| submission.queue_type == queue_type)
        && submission.signal_semaphores.is_empty()
    {
        submission.command_buffers.push(batch.command_buffer);
        submission.signal_semaphores.append(&mut signal_semaphores);
        return;
    }
    submissions.push(Submission {
        queue_type,
        command_buffers: vec![batch.command_buffer],
        wait_stages: vec![PipelineStageFlags::ALL_COMMANDS; wait_semaphores.len()],
        wait_semaphores,
        signal_semaphores,
    });
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle;

    use super::*;
    use crate::renderers::{id::RendererId, vulkan::sync::VulkanSemaphore};

    fn batch(command_buffer: u64, waits: &[u64], signals: &[u64]) -> CommandBatch {
        let semaphores = |handles: &[u64]| {
            handles
                .iter()
                .map(|handle| VulkanSemaphore::new(RendererId::new(), Semaphore::from_raw(*handle)))
                .collect::<Vec<_>>()
        };
        CommandBatch {
            command_buffer: CommandBuffer::from_raw(command_buffer),
            recorded: true,
            wait_semaphores: semaphores(waits),
            signal_semaphores: semaphores(signals),
        }
    }

    fn order(submissions: &[Submission]) -> Vec<(QueueType, Vec<u64>)> {
        submissions
            .iter()
            .map(|submission| {
                (
                    submission.queue_type,
                    submission
                        .command_buffers
                        .iter()
                        .map(|command_buffer| command_buffer.as_raw())
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    }

    #[test]
    fn test_without_semaphores() {
        let mut empty = batch(9, &[], &[]);
        empty.recorded = false;
        let submissions = create_submissions(
            &[
                (QueueType::Graphics, &[batch(2, &[], &[])]),
                (QueueType::Transfer, &[batch(1, &[], &[])]),
                (QueueType::Transfer, &[empty]),
                (QueueType::Compute, &[batch(3, &[], &[])]),
            ],
            &batch(4, &[], &[]),
            true,
            None,
        );
        assert_eq!(
            order(&submissions),
            [
                (QueueType::Transfer, vec![1]),
                (QueueType::Compute, vec![3]),
                (QueueType::Graphics, vec![2, 4]),
            ]
        );
    }

    #[test]
    fn test_across_queues() {
        let submissions = create_submissions(
            &[
                (
                    QueueType::Graphics,
                    &[batch(1, &[], &[1]), batch(2, &[2], &[])],
                ),
                (
                    QueueType::Compute,
                    &[batch(3, &[1], &[2]), batch(4, &[], &[3])],
                ),
            ],
            &batch(5, &[3], &[]),
            false,
            None,
        );
        assert_eq!(
            order(&submissions),
            [
                (QueueType::Graphics, vec![1]),
                (QueueType::Compute, vec![3]),
                (QueueType::Compute, vec![4]),
                (QueueType::Graphics, vec![2]),
                (QueueType::Graphics, vec![5]),
            ]
        );
        assert_eq!(submissions[1].wait_semaphores, [Semaphore::from_raw(1)]);
        assert_eq!(
            submissions[1].wait_stages,
            [PipelineStageFlags::ALL_COMMANDS]
        );
        assert_eq!(submissions[1].signal_semaphores, [Semaphore::from_raw(2)]);
    }

    #[test]
    fn test_across_threads() {
        let submissions = create_submissions(
            &[
                (QueueType::Graphics, &[batch(1, &[1], &[])]),
                (QueueType::Graphics, &[batch(2, &[], &[1])]),
            ],
            &batch(3, &[], &[]),
            false,
            None,
        );
        assert_eq!(
            order(&submissions),
            [
                (QueueType::Graphics, vec![2]),
                (QueueType::Graphics, vec![1, 3]),
            ]
        );
    }

    #[test]
    fn test_missing_signal() {
        let debugger = Debugger::default();
        let submissions = create_submissions(
            &[(QueueType::Compute, &[batch(1, &[1], &[])])],
            &batch(2, &[2], &[]),
            false,
            Some(&debugger),
        );
        assert_eq!(
            order(&submissions),
            [
                (QueueType::Compute, vec![1]),
                (QueueType::Graphics, vec![2]),
            ]
        );
        assert!(
            submissions
                .iter()
                .all(|submission| submission.wait_semaphores.is_empty())
        );
        assert_eq!(debugger.logs().len(), 2);
    }

    #[test]
    fn test_missing_wait() {
        let debugger = Debugger::default();
        let submissions = create_submissions(
            &[(
                QueueType::Graphics,
                &[batch(1, &[], &[1, 2]), batch(2, &[2], &[])],
            )],
            &batch(3, &[], &[]),
            false,
            Some(&debugger),
        );
        assert_eq!(submissions[0].signal_semaphores, [Semaphore::from_raw(2)]);
        assert!(debugger.logs().is_empty());
    }

    #[test]
    fn test_cyclic_waits() {
        let debugger = Debugger::default();
        let submissions = create_submissions(
            &[
                (QueueType::Graphics, &[batch(1, &[3], &[])]),
                (QueueType::Transfer, &[batch(2, &[1], &[2])]),
                (QueueType::Compute, &[batch(3, &[2], &[1, 3])]),
            ],
            &batch(4, &[], &[]),
            false,
            Some(&debugger),
        );
        assert_eq!(debugger.logs().len(), 1);
        assert_eq!(
            order(&submissions),
            [
                (QueueType::Compute, vec![3]),
                (QueueType::Graphics, vec![1, 4]),
                (QueueType::Transfer, vec![2]),
            ]
        );
        assert!(submissions[0].wait_semaphores.is_empty());
        assert_eq!(submissions[1].wait_semaphores, [Semaphore::from_raw(3)]);
        assert_eq!(submissions[2].wait_semaphores, [Semaphore::from_raw(1)]);
        assert!(submissions[2].signal_semaphores.is_empty());
    }

    #[test]
    fn test_transfer_waiting_for_graphics() {
        let debugger = Debugger::default();
        let submissions = create_submissions(
            &[
                (QueueType::Transfer, &[batch(1, &[1], &[])]),
                (QueueType::Graphics, &[batch(2, &[], &[1])]),
            ],
            &batch(3, &[], &[]),
            true,
            Some(&debugger),
        );
        assert_eq!(debugger.logs().len(), 1);
        assert_eq!(
            order(&submissions),
            [
                (QueueType::Transfer, vec![1]),
                (QueueType::Graphics, vec![2, 3]),
            ]
        );
    }
}
