# Version 0.6.0

Version 0.6.0 is an independent replication protocol for the small Version 0.5
product-kernel signal.

- freezes task-specific Version 0.5 hyperparameters;
- supplies a new 50,000-spectrum generator configuration with seed `20260826`;
- compares exact angle-statevector and analytic classical product kernels;
- adds frozen RBF, linear, quadratic-polynomial, and Laplacian controls;
- saves sample identifiers, true labels, and every model prediction;
- reports stratified paired-bootstrap intervals and exact McNemar tests;
- evaluates four-class and both physically defined binary tasks on test data;
- repeats validation subsampling across 20 seeds;
- uses shared Gaussian perturbations in reflectance space for robustness tests;
- enforces a conservative, prespecified replication decision rule.
