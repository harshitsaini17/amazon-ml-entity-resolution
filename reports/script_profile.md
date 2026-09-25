# Script profile (measured before Stage 1 implementation)

Sampled 400,000 lines per file for script blocks, and 124,891 ground-truth true
pairs (seed 42, ~12% of the first 300k train GT rows) for cross-script rates.

## Scripts present per file

| File | Dominant non-ASCII blocks | Combining marks per 400k lines |
| --- | --- | --- |
| train_source1 | Latin-ext only (366 chars) | 0 |
| train_source2 | Devanagari 739,857; Telugu 113,370; Kannada 108,792; Tamil 105,483; Bengali 94,198; Gujarati 79,245 | Devanagari 288,350; Telugu 52,484; Tamil 48,179; Kannada 47,490 |
| train_source3 | Devanagari 478,856; Telugu 72,068; Tamil 68,353; Kannada 66,817 | Devanagari 186,814; Telugu 33,011 |
| test_source1 | Latin-ext 30,683; Punct 479 | 0 |
| test_source2 | Devanagari 893,127; Telugu 143,199; Kannada 137,311; Tamil 127,753 | Devanagari 348,648; Telugu 66,227 |
| test_source3 | Devanagari 574,599; Telugu 87,602; Kannada 84,520 | Devanagari 223,810 |

**Source 1 is Latin-only in both splits. Source 2 and Source 3 carry heavy
native-script text.** France S1 rows are 38.9% non-ASCII but accented Latin
(`President`, `Sante`), not a separate script.

## Cross-script true pairs (n = 124,891)

| S1 name script | Match name script | Pairs | Share |
| --- | --- | --- | --- |
| latin | latin | 116,251 | 93.08% |
| latin | devanagari | 4,939 | 3.95% |
| latin | telugu | 719 | 0.58% |
| latin | tamil | 671 | 0.54% |
| latin | kannada | 636 | 0.51% |
| latin | bengali | 570 | 0.46% |
| latin | gujarati | 537 | 0.43% |
| latin | malayalam | 314 | 0.25% |

- Latin S1 name vs non-Latin match name: **8,640 = 6.92%** of true pairs.
- Latin S1 address vs non-Latin match address: **5,539 = 4.44%**.
- Non-Latin in **both** name and address: **24 = 0.02%**.

## Consequences

1. **Character 3-gram cosine is structurally 0 for cross-script name pairs.** No
   shared n-grams exist between Latin and Devanagari. R1 (name) cannot retrieve
   the 6.92%; they must come from R2 (address) or R3 (combined). Because only
   0.02% are non-Latin on both fields, union recall can still clear G2.2, but the
   address retriever is load-bearing for ~7% of true pairs rather than a
   secondary signal. This is direct evidence for H6 and is reported as such.
2. **Blanket `\p{M}` removal after NFKD would destroy Devanagari, Telugu, Tamil,
   Kannada, Bengali and Gujarati vowel signs**, which are meaning-bearing, not
   accents. Marks are therefore stripped **only when they follow a Latin base
   letter** (`([\p{Latin}])\p{M}+` -> `$1`), which handles French accents while
   leaving Indic text intact. No transliteration is attempted: it would need
   external data, which the spec forbids.
