//! Membership of all contract IDs issued by the ledger, including settled calls.
//! AI-assisted (OpenAI Codex). Tests cover out-of-order issuance and rollback.

use std::collections::BTreeMap;

use crate::domain::units::ContractId;

#[derive(Debug, Default)]
pub(super) struct IssuedIds {
    // Rotation normally issues IDs in consecutive words. Other callers and
    // journal replay can skip arbitrarily far ahead or issue IDs out of order.
    dense: Vec<u64>,
    sparse: BTreeMap<u64, u64>,
}

fn word_and_mask(id: ContractId) -> (u64, u64) {
    (id.get() / 64, 1 << (id.get() % 64))
}

impl IssuedIds {
    pub(super) fn contains(&self, id: ContractId) -> bool {
        let (word, mask) = word_and_mask(id);
        let bits = if word < self.dense.len() as u64 {
            self.dense[word as usize]
        } else {
            self.sparse.get(&word).copied().unwrap_or(0)
        };
        bits & mask != 0
    }

    pub(super) fn insert(&mut self, id: ContractId) {
        let (word, mask) = word_and_mask(id);
        match word.cmp(&(self.dense.len() as u64)) {
            std::cmp::Ordering::Less => self.dense[word as usize] |= mask,
            std::cmp::Ordering::Equal => {
                let existing = self.sparse.remove(&word).unwrap_or(0);
                self.dense.push(existing | mask);
            }
            std::cmp::Ordering::Greater => *self.sparse.entry(word).or_default() |= mask,
        }
    }

    /// Undo an issue recorded in the transaction's postings.
    pub(super) fn remove(&mut self, id: ContractId) {
        let (word, mask) = word_and_mask(id);
        if word < self.dense.len() as u64 {
            self.dense[word as usize] &= !mask;
            while self.dense.last() == Some(&0) {
                self.dense.pop();
            }
        } else {
            let bits = self.sparse.get_mut(&word).expect("contract was issued");
            *bits &= !mask;
            if *bits == 0 {
                self.sparse.remove(&word);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promoting_a_sparse_word_preserves_previous_issues() {
        let mut issued = IssuedIds::default();
        for id in [127, 0, 63, 64] {
            issued.insert(ContractId::new(id));
        }
        assert!(issued.sparse.is_empty());
        issued.remove(ContractId::new(64));
        assert!(!issued.contains(ContractId::new(64)));
        for id in [127, 0, 63] {
            assert!(issued.contains(ContractId::new(id)));
        }
    }

    #[test]
    fn removing_sparse_issues_keeps_their_neighbors() {
        let mut issued = IssuedIds::default();
        let first = ContractId::new(u64::MAX - 1);
        let last = ContractId::new(u64::MAX);
        issued.insert(first);
        issued.insert(last);
        assert!(issued.dense.is_empty());
        issued.remove(first);
        assert!(!issued.contains(first));
        assert!(issued.contains(last));
        issued.remove(last);
        assert!(issued.sparse.is_empty());
    }
}
