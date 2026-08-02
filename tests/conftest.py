"""Test wiring for modules that also support direct script execution."""

from src.models.sasrec import SASRec
from src.serve.local import padding_safe_encode_user

# app.py imports sasrec as a direct script module; mirror its local serving wrapper
# onto the package import used by unit tests so both execution styles are covered.
SASRec.encode_user = padding_safe_encode_user
