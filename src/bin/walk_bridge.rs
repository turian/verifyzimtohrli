//! Export ranked prefix costs and observed Rust paths for scripts/WalkBridge.lean.
use verifyzimtohrli::alignment::from_costs;

fn main() {
    for rows in 1..=4 {
        for cols in 1..=4 {
            let n = (rows - 1) * (cols - 1);
            for bits in 0..(1_usize << n) {
                let interior: Vec<_> = (0..n).map(|bit| ((bits >> bit) & 1) as f64).collect();
                let trace = from_costs(rows, cols, &interior).unwrap();
                let costs: Vec<_> = trace.prefix.into_iter().flatten().collect();
                assert!(costs.iter().all(|x| x.is_finite()));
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
