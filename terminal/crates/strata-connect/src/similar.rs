use std::collections::HashMap;

/// The longest block `a[i..i + k] == b[j..j + k]` inside the given ranges, the earliest one first (Python's
/// `SequenceMatcher.find_longest_match` without junk); `places` holds where each character is in `b`.
fn longest(
    a: &[char],
    places: &HashMap<char, Vec<usize>>,
    range: (usize, usize, usize, usize),
) -> (usize, usize, usize) {
    let (alo, ahi, blo, bhi) = range;
    let mut best = (alo, blo, 0);
    let mut lengths: HashMap<usize, usize> = HashMap::new();
    for (i, c) in a.iter().enumerate().take(ahi).skip(alo) {
        let mut next = HashMap::new();
        for &j in places.get(c).map_or(&[][..], Vec::as_slice) {
            if j < blo {
                continue;
            }
            if j >= bhi {
                break;
            }
            let k = j
                .checked_sub(1)
                .and_then(|p| lengths.get(&p))
                .copied()
                .unwrap_or(0)
                + 1;
            next.insert(j, k);
            if k > best.2 {
                best = (i + 1 - k, j + 1 - k, k);
            }
        }
        lengths = next;
    }
    best
}

/// How alike two texts are, from 0 to 1: twice the matched characters over both lengths (Python's `SequenceMatcher.ratio`).
fn ratio(a: &[char], b: &[char]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut places: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, c) in b.iter().enumerate() {
        places.entry(*c).or_default().push(j);
    }
    let mut matched = 0;
    let mut queue = vec![(0, a.len(), 0, b.len())];
    while let Some(range) = queue.pop() {
        let (alo, ahi, blo, bhi) = range;
        let (i, j, k) = longest(a, &places, range);
        if k > 0 {
            matched += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    2.0 * matched as f64 / (a.len() + b.len()) as f64
}

/// The option most like `word` when it is at least half alike (case does not matter), as Python's
/// `difflib.get_close_matches(word, options, n=1, cutoff=0.5)` picks it.
pub fn closest<'a>(word: &str, options: &[&'a str]) -> Option<&'a str> {
    let word: Vec<char> = word.to_lowercase().chars().collect();
    options
        .iter()
        .map(|option| {
            let lower = option.to_lowercase();
            let score = ratio(&lower.chars().collect::<Vec<_>>(), &word);
            (score, lower, *option)
        })
        .filter(|(score, _, _)| *score >= 0.5)
        .max_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)))
        .map(|(_, _, option)| option)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    #[test]
    fn the_ratio_is_pythons() {
        assert_eq!(ratio(&chars("opencode"), &chars("opncode")), 14.0 / 15.0);
        assert_eq!(ratio(&chars("abcd"), &chars("bcde")), 0.75);
        assert_eq!(ratio(&chars("qabxcd"), &chars("abycdf")), 2.0 * 4.0 / 12.0);
        assert_eq!(ratio(&chars(""), &chars("")), 1.0);
        assert_eq!(ratio(&chars("a"), &chars("")), 0.0);
    }

    #[test]
    fn the_closest_option_wins_and_ties_go_to_the_later_name() {
        let ids = ["opencode", "codex", "claude-code", "pi", "omp"];
        assert_eq!(closest("OPNCODE", &ids), Some("opencode"));
        assert_eq!(closest("claud", &ids), Some("claude-code"));
        assert_eq!(closest("xyz", &ids), None);
        assert_eq!(closest("ab", &["aa", "bb"]), Some("bb"));
    }
}
