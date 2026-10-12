export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
export XLA_PYTHON_CLIENT_MEM_FRACTION=.1 && \
python ../../train_rema.py "$@" \
    --exp_name=static_tube_insert \
    --checkpoint_path=first_run \
    --rema_memory_path=../../memory/static_tube_insert.pkl \
    --actor \
