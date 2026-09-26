# Thin wrappers over scripts/pipeline.sh; see README.md for what each step does.
PIPE := scripts/pipeline.sh
TEAM ?= team

.PHONY: setup prepare train test evaluate validate package all tests

setup:     ; $(PIPE) setup
prepare:   ; $(PIPE) prepare
train:     ; $(PIPE) train
test:      ; $(PIPE) test
evaluate:  ; $(PIPE) evaluate $(LAYERS)
validate:  ; $(PIPE) validate
package:   ; $(PIPE) package $(TEAM)
all:       ; $(PIPE) all

# Unit tests (the `test` target is the test split, not pytest).
tests:     ; .venv/bin/python -m pytest -q
