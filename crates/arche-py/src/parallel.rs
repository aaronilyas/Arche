//! Order-preserving parallel map over scoped threads that live only for the duration of one call.
//! Inputs: `&[T]` and `Fn(&T) -> R`; output: `Vec<R>` in input order.

use std::num::NonZeroUsize;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{available_parallelism, scope, Builder};

/// Applies `f` to every item, using up to one worker per available core; the caller is one of them.
///
/// There is deliberately no global pool: its threads would not exist in a `fork()`ed child, which would
/// then wait for them forever. A panic in `f` resumes on the calling thread.
pub fn map_ordered<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    if items.len() <= 1 {
        return items.iter().map(f).collect();
    }
    let workers = available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(items.len());
    let next = AtomicUsize::new(0);
    // Each worker claims the next unclaimed item until none are left.
    let work = || {
        let claim = || {
            let index = next.fetch_add(1, Ordering::Relaxed);
            items.get(index).map(|item| (index, item))
        };
        std::iter::from_fn(claim)
            .map(|(index, item)| (index, f(item)))
            .collect::<Vec<_>>()
    };

    let mut results = scope(|scope| {
        // A thread the system refuses to start only means fewer workers: the caller drains the queue.
        let handles: Vec<_> = (1..workers)
            .map_while(|_| Builder::new().spawn_scoped(scope, work).ok())
            .collect();
        let mut results = work();
        for handle in handles {
            results.extend(handle.join().unwrap_or_else(|panic| resume_unwind(panic)));
        }
        results
    });
    results.sort_unstable_by_key(|&(index, _)| index);
    results.into_iter().map(|(_, result)| result).collect()
}
