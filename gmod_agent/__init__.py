import os

# numpy's maths library starts a thread per core and keeps them spinning: for the small matrices here
# (the sound model) that is 20 times the CPU for the same speed, taken from the game
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
