# Security policy

## Supported versions

Security fixes are applied to the latest tagged release and the default development branch.
Research results remain bound to the exact tagged protocol that generated them; a security fix
that can alter numerical results requires a new protocol version and new reportable artifacts.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability, leaked credential, or unsafe artifact.
Use GitHub's private vulnerability-reporting feature after the repository is published. Until that
feature is enabled, contact the repository owner through the private contact method shown on the
owner's GitHub profile. Include affected versions, reproduction steps, impact, and any suggested
mitigation. Do not include raw WISDM data or personal data in the report.

## Scope

Relevant reports include unsafe file handling, command execution, artifact-lineage bypasses,
dependency vulnerabilities, and ways to overwrite or mislabel reportable results. Scientific
disagreements and requests for additional experiments belong in the public issue tracker.
