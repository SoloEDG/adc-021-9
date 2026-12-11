PYTHON ?= python3
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
.PHONY: check demo bench verify-shared
check:
	$(PYTHON) -m compileall -q contrastive tests benchmarks
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) -m contrastive --pairs 17 --workers 3 --batch 11 --steps 2
demo-shared:
	$(PYTHON) -m contrastive --pairs 24 --workers 3 --batch 8 --steps 1 --seed 128 \
	  --hidden 64 --embedding 32 --sharing examples/shared_projection.json \
	  --checkpoint /tmp/shared_projection_demo.json
bench:
	$(PYTHON) benchmarks/run.py
verify-shared:
	$(PYTHON) benchmarks/verify_shared.py
