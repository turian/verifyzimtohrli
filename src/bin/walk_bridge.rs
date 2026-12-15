//! Export ranked prefix costs and observed Rust paths for scripts/WalkBridge.lean.
use verifyzimtohrli::alignment::from_costs;

fn valid_prefix(prefix: &[Vec<f64>], rows: usize, cols: usize) -> bool {
    prefix.len() == rows
        && prefix.iter().enumerate().all(|(i, row)| {
            row.len() == cols
                && row.iter().enumerate().all(|(j, &cost)| {
                    // The origin is ordinary, even when one or both axes are singletons.
                    if (i == 0) != (j == 0) {
                        cost == f64::MAX
                    } else {
                        cost.is_finite() && cost < f64::MAX
                    }
                })
        })
}

fn main() {
    for rows in 1..=4 {
        for cols in 1..=4 {
            let n = (rows - 1) * (cols - 1);
            for bits in 0..(1_usize << n) {
                let interior: Vec<_> = (0..n).map(|bit| ((bits >> bit) & 1) as f64).collect();
                let trace = from_costs(rows, cols, &interior).unwrap();
                assert!(
                    valid_prefix(&trace.prefix, rows, cols),
                    "invalid prefix or sentinel at {rows}×{cols} mask {bits}"
                );
                let costs: Vec<_> = trace.prefix.into_iter().flatten().collect();
                // Counting strictly cheaper cells preserves equality, including signed zero.
                let ranks = costs
                    .iter()
                    .map(|x| costs.iter().filter(|&y| y < x).count());
                let &(i, j) = trace.path.last().unwrap();
                let mut fields = vec![rows, cols, bits];
                fields.extend(ranks);
                fields.extend([trace.path.len(), i, j]);
                fields.extend(trace.path.into_iter().flat_map(|(r, c)| [r, c]));
                println!(
                    "{}",
                    fields
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_both_borders_and_ordinary_cells_even_without_a_move() {
        for (rows, cols) in [(1, 1), (1, 4), (4, 1), (2, 3), (3, 2)] {
            let local = vec![1.0; (rows - 1) * (cols - 1)];
            let mut prefix = from_costs(rows, cols, &local).unwrap().prefix;
            assert!(valid_prefix(&prefix, rows, cols));
            let last = prefix.pop().unwrap();
            assert!(!valid_prefix(&prefix, rows, cols));
            prefix.push(last.clone());
            prefix.push(last);
            assert!(!valid_prefix(&prefix, rows, cols));
            prefix.truncate(rows);
            assert!(valid_prefix(&prefix, rows, cols));
            for i in 0..rows {
                let last = prefix[i].pop().unwrap();
                assert!(!valid_prefix(&prefix, rows, cols));
                prefix[i].extend([last, last]);
                assert!(!valid_prefix(&prefix, rows, cols));
                prefix[i].truncate(cols);
                assert!(valid_prefix(&prefix, rows, cols));
                for j in 0..cols {
                    let cost = prefix[i][j];
                    // A finite impostor can still exceed every ordinary cost.
                    for invalid in [
                        f64::NAN,
                        f64::INFINITY,
                        if cost == f64::MAX { 1e100 } else { f64::MAX },
                    ] {
                        prefix[i][j] = invalid;
                        assert!(!valid_prefix(&prefix, rows, cols));
                    }
                    prefix[i][j] = cost;
                }
            }
            assert!(valid_prefix(&prefix, rows, cols));
        }
    }
}
