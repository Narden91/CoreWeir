//! Fixed-capacity circular buffer with zero post-construction heap allocations.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Fixed-capacity ring buffer retaining at most the `N` most recent items.
///
/// Allocates `N` element slots once in [`Self::new`] and overwrites oldest entries
/// in-place without reallocating or growing heap memory.
pub struct RingBuffer<T, const N: usize> {
    storage: Vec<T>,
    head: usize,
}

impl<T, const N: usize> RingBuffer<T, N> {
    /// Creates an empty ring buffer with fixed capacity `N`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            storage: Vec::with_capacity(N),
            head: 0,
        }
    }

    /// Compile-time maximum capacity `N`.
    #[inline]
    #[must_use]
    pub const fn cap(&self) -> usize {
        N
    }

    /// Backing vector capacity (remains `<= N` for the lifetime of the buffer).
    #[inline]
    #[must_use]
    pub fn backing_capacity(&self) -> usize {
        self.storage.capacity()
    }

    /// Number of stored items (`0..=N`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// Returns `true` when no items are stored.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    /// Returns `true` when `len() == N`.
    #[inline]
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.storage.len() == N
    }

    /// Pushes `value`, overwriting the oldest entry in-place once full.
    pub fn push(&mut self, value: T) {
        if N == 0 {
            return;
        }
        if self.storage.len() < N {
            self.storage.push(value);
        } else {
            self.storage[self.head] = value;
            self.head = (self.head + 1) % N;
        }
    }

    /// Removes all items while preserving the pre-allocated capacity `N`.
    pub fn clear(&mut self) {
        self.storage.clear();
        self.head = 0;
    }

    /// Most recently pushed item, if any.
    #[must_use]
    pub fn latest(&self) -> Option<&T> {
        if self.storage.is_empty() {
            return None;
        }
        if self.storage.len() < N {
            self.storage.last()
        } else {
            let idx = (self.head + N - 1) % N;
            self.storage.get(idx)
        }
    }

    /// Oldest retained item, if any.
    #[must_use]
    pub fn oldest(&self) -> Option<&T> {
        if self.storage.is_empty() {
            return None;
        }
        if self.storage.len() < N {
            self.storage.first()
        } else {
            self.storage.get(self.head)
        }
    }

    /// Returns the item at chronological index `index` (`0` is oldest).
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index >= self.storage.len() {
            return None;
        }
        if self.storage.len() < N {
            self.storage.get(index)
        } else {
            self.storage.get((self.head + index) % N)
        }
    }

    /// Iterates over retained items in chronological (oldest-to-newest) order.
    pub fn iter(&self) -> RingIter<'_, T> {
        if self.storage.len() < N || self.head == 0 {
            RingIter {
                first: self.storage.iter(),
                second: [].iter(),
            }
        } else {
            let (tail, front) = self.storage.split_at(self.head);
            RingIter {
                first: front.iter(),
                second: tail.iter(),
            }
        }
    }

    /// Replaces the contents from `other` without changing backing capacity `N`.
    pub fn copy_from_ring(&mut self, other: &Self)
    where
        T: Clone,
    {
        self.storage.clear();
        self.head = 0;
        for item in other.iter() {
            self.push(item.clone());
        }
    }
}

impl<T, const N: usize> Default for RingBuffer<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone, const N: usize> Clone for RingBuffer<T, N> {
    fn clone(&self) -> Self {
        let mut cloned = Self::new();
        for item in self.iter() {
            cloned.push(item.clone());
        }
        cloned
    }
}

impl<T: fmt::Debug, const N: usize> fmt::Debug for RingBuffer<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T: PartialEq, const N: usize> PartialEq for RingBuffer<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().zip(other.iter()).all(|(a, b)| a == b)
    }
}

impl<T: Eq, const N: usize> Eq for RingBuffer<T, N> {}

impl<T: Serialize, const N: usize> Serialize for RingBuffer<T, N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for RingBuffer<T, N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let items = Vec::<T>::deserialize(deserializer)?;
        let mut ring = Self::new();
        for item in items {
            ring.push(item);
        }
        Ok(ring)
    }
}

/// Chronological iterator over a [`RingBuffer`].
pub struct RingIter<'a, T> {
    first: std::slice::Iter<'a, T>,
    second: std::slice::Iter<'a, T>,
}

impl<'a, T> Iterator for RingIter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        self.first.next().or_else(|| self.second.next())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.first.len() + self.second.len();
        (rem, Some(rem))
    }
}

impl<'a, T> ExactSizeIterator for RingIter<'a, T> {}
