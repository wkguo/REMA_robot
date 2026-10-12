export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
export XLA_PYTHON_CLIENT_MEM_FRACTION=.3 && \
python ../../train_rema.py "$@" \
    --exp_name=static_tube_insert \
    --checkpoint_path=first_run \
    --demo_path=... \
    --learner \
