# is-it-slop-preprocessing

Text cleaner and tokenizer shared by the training pipeline (`python/curation`) and the model, so training data is cleaned the way inference input is. Internal: not published, no stability guarantee.

```python
from is_it_slop_preprocessing import clean_for_training, count_tokens

clean_for_training(["  Some   raw text "])  # ["Some raw text"]
count_tokens(["Some raw text"])  # [3]   (joint-32k)
```

`clean_for_training`, `clean_for_inference`, `trim_edges`, `count_tokens` and `tokenize` each take any iterable of strings (a list, a polars `Series`) and return a list. The bindings live in the `is-it-slop-preprocessing-python` workspace crate (`python/preprocessing/rust/src/lib.rs`), built with maturin; the layout mirrors `python/is-it-slop`.
