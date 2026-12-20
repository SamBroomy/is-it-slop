# is-it-slop-preprocessing

The text cleaner and tokenizer the is-it-slop model is trained with, as a small Python package. The dataset pipeline (`python/curation`) uses it so training data is cleaned by exactly the code the Rust training crate and the model use; inference applies the universal and markdown cleaner. Internal: not published, not a supported API.

```python
from is_it_slop_preprocessing import clean_for_training, count_tokens

clean_for_training(["  Some   raw text "])  # ["Some raw text"]
count_tokens(["Some raw text"])  # [3]   (joint-32k)
```

`clean_for_training`, `clean_for_inference`, `trim_edges`, `count_tokens` and `tokenize` each take any iterable of strings (a list, a polars `Series`) and return a list. The bindings live in the `is-it-slop-preprocessing-python` workspace crate (`python/preprocessing/rust/src/lib.rs`), built with maturin; the layout mirrors `python/is-it-slop`.
