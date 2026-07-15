# HMDB51 stage corpus audit

This is a read-only, rule-based audit. No corpus entry was rewritten.

- Classes audited: 51
- Classes flagged for manual review: 24

| class | cyclic | static/continuous | generic | semantic error | notes |
|---|---:|---:|---:|---:|---|
| chew | True | False | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily; contains a weakly or non-visually observable phrase |
| clap | True | False | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily |
| climb stairs | True | False | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily |
| dribble | True | True | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily; continuous/static evidence may not contain three distinct temporal stages |
| drink | False | False | False | True | stage 3 says 'inhaling the liquid'; likely verb-level semantic error |
| flic flac | False | False | True | False | multiple descriptions are generic transition templates |
| handstand | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| hug | False | False | False | False | contains a weakly or non-visually observable phrase |
| kiss | False | False | False | False | contains a weakly or non-visually observable phrase |
| push | False | True | True | False | continuous/static evidence may not contain three distinct temporal stages; multiple descriptions are generic transition templates |
| ride bike | True | True | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily; continuous/static evidence may not contain three distinct temporal stages |
| ride horse | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| shake hands | True | False | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily |
| stand | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| sword | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| walk | True | True | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily; continuous/static evidence may not contain three distinct temporal stages |
| wave | True | False | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily |
| smile | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| pour | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| pushup | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| run | True | True | False | False | ordered three-slot decomposition may cut a cyclic/repetitive action arbitrarily; continuous/static evidence may not contain three distinct temporal stages |
| sit | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| smoke | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
| talk | False | True | False | False | continuous/static evidence may not contain three distinct temporal stages |
