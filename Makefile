.PHONY: test

PYTHON ?= python

test:
	$(PYTHON) -m pytest tests -v

# Eval-gate and motion-conversion targets are added here as the corresponding
# knockout/eval/ and motion/convert/ modules are rebuilt against soma23 —
# see docs/eval-gates-catalog.md for what to (re)build.
