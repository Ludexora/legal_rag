# Temporary Trivy no-fix exception

This repository has a narrowly scoped exception for the Critical/High Debian OS findings listed in `.github/security/trivy-no-fix-allowlist.tsv`.

- Reviewed against the complete local Trivy 0.77.0 remediation inventory dated 2026-12-09.
- Every tuple is explicit: CVE, package, and installed version.
- Every excepted finding had an empty Trivy fixed version at review time.
- The exception is valid through 2026-12-24 (UTC) and fails closed afterward.
- A finding is blocked if its tuple is absent, its installed version changes, or Trivy reports a fixed version.
- The all-severity JSON scan artifact remains uploaded before gate enforcement.
- Application tests and the production Docker build remain mandatory.

The exception supports the time-bounded December 11 academic demonstration. Runtime mitigations remain: private database/RAG ports, reverse-proxy boundaries, container resource limits/restart policies, no interactive container access, and no attacker-controlled XML ingestion. Rebuild and remove entries as Debian fixes become available.
