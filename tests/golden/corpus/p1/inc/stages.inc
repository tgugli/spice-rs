* A unity-gain buffered RC section, for the phase 1 include tests.
.subckt rcbuf in out
R1 in x 1k
C1 x 0 15n
E1 out 0 x 0 1
.ends rcbuf
