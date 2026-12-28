# Diagnostic conservative visibility broad phase (765)

This branch is unadopted until all original shared setup and continuation checks
pass. It retains the original reference implementation as ray_depth_serial_765.py.

A source rectangle is enclosed in a sphere of radius h0*norm(u)+h1*norm(v).
For a sphere not containing the sonar origin, every incident ray lies within
asin(radius/norm(centre)) of its centre direction. Two disjoint cones cannot share
a source ray and a blocker intersection. Reject only pairs whose direction dot
product is below cos(sum of half angles), padded conservatively by 1e-6. Spheres
containing the origin, nonfinite bound calculations and sums >= pi retain pairs.
The padding only retains extra candidates. It never changes a hit predicate.
All retained blockers use the same homogeneous float64 filters, exact rational
fallback, half-open support, representation-coincidence and 16x16 quadrature.
Opacity is still tested by the original predicate. No emission, footprint,
blur, hard elevation admission, soft beam or deposition changes.

The broad phase changes matrix widths. Floating intermediate rounding can differ;
visibility equivalence must therefore be tested, rather than inferred from speed.
The tolerance declaration and full experiment receipts live in experiment 765.
