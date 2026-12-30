# 800 prospective stop policy
The binding review replaces the geometry pass bars with normal-error reduction,
truthward efficiency, strict-identity retention and skin bounds. Compute hard
truth first: its xyz gradient must be EXACTLY zero, with no numerical tolerance.
If this fails, stop before perturbed gradients or implementing S (correction 4).
Do not cast the live prediction, change the residual, retain a float64 target,
or waive the zero-gradient bar: these would change the explicit contract.
The float32 target is assembled from the unchanged production prediction after
all coefficients, nuisance terms, masks and clipping. It is promoted by the
unchanged float64 loss just as the production target is. No noise, extra blur,
clipping, or float16 round trip is added.
If truth passes, four hard gradients precede S; all E_H >= .90 stops HARD-TRUTHWARD.
No stepped geometry is authorized without full S fixtures and measured complete
forecast admission. None of those unqualified rows can be labelled failure of S.
