
# PRAB Engine v32.1 — CUH Neurosurgery

**Fix:** Prevent `UnicodeEncodeError` by sanitizing the API key (strip zero‑width & non‑ASCII) and by avoiding non‑ASCII env headers.

- Same v32 engine behaviour (hard filter, negation-aware triggers, benign SDH guard, enforced paragraphing).
- DEBUG toggle in sidebar.
