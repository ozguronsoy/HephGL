use std::collections::HashSet;

use ash::vk::{CommandBuffer, PipelineStageFlags, Semaphore};

use crate::{Error, Result, renderers::vulkan::thread::CommandBatch};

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
pub(super) fn create_submissions(
    thread_batches: &[(QueueType, &[CommandBatch])],
    present_batch: &CommandBatch,
    transfer_first: bool,
) -> Result<Vec<Submission>> {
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
    let mut signaled_semaphores = HashSet::new();
    // The index of the next batch for each element of `thread_batches`.
    let mut positions = vec![0; thread_batches.len()];
    while remaining != 0 {
        let previous_remaining = remaining;
        for (position, &(queue_type, batches)) in positions.iter_mut().zip(thread_batches) {
            if transfer_first && queue_type == QueueType::Graphics && remaining_transfers != 0 {
                continue;
            }
            for batch in &batches[*position..] {
                if !is_ready(batch, &signaled_semaphores) {
                    break;
                }
                if batch.recorded {
                    add_batch(&mut submissions, queue_type, batch);
                    signaled_semaphores.extend(
                        batch
                            .signal_semaphores
                            .iter()
                            .map(|semaphore| semaphore.semaphore),
                    );
                }
                *position += 1;
                remaining -= 1;
                if queue_type == QueueType::Transfer {
                    remaining_transfers -= 1;
                }
            }
        }
        if remaining == previous_remaining {
            return Err(invalid_wait_error());
        }
    }
    if !is_ready(present_batch, &signaled_semaphores) {
        return Err(invalid_wait_error());
    }
    add_batch(&mut submissions, QueueType::Graphics, present_batch);
    Ok(submissions)
}

/// Checks whether all semaphores the batch waits for are signaled.
fn is_ready(batch: &CommandBatch, signaled_semaphores: &HashSet<Semaphore>) -> bool {
    batch
        .wait_semaphores
        .iter()
        .all(|semaphore| signaled_semaphores.contains(&semaphore.semaphore))
}

fn invalid_wait_error() -> Error {
    Error::invalid_operation(
        "Commands wait for semaphores that are not signaled in the same frame, or the waits are cyclic.",
    )
}

/// Adds the batch to the last submission of the queue, or to a new one if they must be separated by
/// a semaphore.
fn add_batch(submissions: &mut Vec<Submission>, queue_type: QueueType, batch: &CommandBatch) {
    let signal_semaphores = batch
        .signal_semaphores
        .iter()
        .map(|semaphore| semaphore.semaphore);
    if batch.wait_semaphores.is_empty()
        && let Some(submission) = submissions
            .iter_mut()
            .rfind(|submission| submission.queue_type == queue_type)
        && submission.signal_semaphores.is_empty()
    {
        submission.command_buffers.push(batch.command_buffer);
        submission.signal_semaphores.extend(signal_semaphores);
        return;
    }
    submissions.push(Submission {
        queue_type,
        command_buffers: vec![batch.command_buffer],
        wait_stages: vec![PipelineStageFlags::ALL_COMMANDS; batch.wait_semaphores.len()],
        wait_semaphores: batch
            .wait_semaphores
            .iter()
            .map(|semaphore| semaphore.semaphore)
            .collect::<Vec<_>>(),
        signal_semaphores: signal_semaphores.collect::<Vec<_>>(),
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
        )
        .unwrap();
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
        )
        .unwrap();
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
        )
        .unwrap();
        assert_eq!(
            order(&submissions),
            [
                (QueueType::Graphics, vec![2]),
                (QueueType::Graphics, vec![1, 3]),
            ]
        );
    }

    #[test]
    fn test_invalid_semaphores() {
        assert!(matches!(
            create_submissions(
                &[(QueueType::Graphics, &[batch(1, &[1], &[])])],
                &batch(2, &[], &[]),
                false
            ),
            Err(Error::InvalidOperation(_))
        ));
        assert!(matches!(
            create_submissions(&[], &batch(1, &[1], &[]), false),
            Err(Error::InvalidOperation(_))
        ));
        assert!(matches!(
            create_submissions(
                &[
                    (QueueType::Graphics, &[batch(1, &[1], &[2])]),
                    (QueueType::Compute, &[batch(2, &[2], &[1])]),
                ],
                &batch(3, &[], &[]),
                false
            ),
            Err(Error::InvalidOperation(_))
        ));
    }
}
