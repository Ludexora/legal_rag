#!/usr/bin/env bash
set -euo pipefail

report="${1:-trivy-results.json}"
allowlist="${2:-.github/security/trivy-no-fix-allowlist.tsv}"
expiry="2026-12-24"
today="${SECURITY_EXCEPTION_TODAY:-$(date -u +%F)}"

[[ -r "$report" ]] || { echo "Missing or unreadable Trivy report: $report" >&2; exit 1; }
[[ -s "$allowlist" ]] || { echo "Missing or empty exception allowlist: $allowlist" >&2; exit 1; }
[[ "$today" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || { echo "Invalid gate date: $today" >&2; exit 1; }

if [[ "$today" > "$expiry" ]]; then
  echo "The reviewed Trivy exception expired after $expiry; blocking all Critical/High findings." >&2
  exit 1
fi

findings=$(mktemp)
unexpected=$(mktemp)
trap 'rm -f "$findings" "$unexpected"' EXIT

jq -r '
  .Results[]?.Vulnerabilities[]?
  | select(.Severity == "CRITICAL" or .Severity == "HIGH")
  | [
      .Severity,
      .VulnerabilityID,
      .PkgName,
      .InstalledVersion,
      (if ((.FixedVersion // "") | length) == 0 then "no-fix" else .FixedVersion end)
    ]
  | @tsv
' "$report" | sort -u > "$findings"

echo "Critical/High Trivy findings:"
if [[ -s "$findings" ]]; then
  cat "$findings"
else
  echo "none"
fi

while IFS=$'\t' read -r severity cve package version fixed; do
  tuple="$cve"$'\t'"$package"$'\t'"$version"
  if [[ "$fixed" != "no-fix" ]]; then
    printf 'Fix available (not excepted): %s\t%s\t%s\t%s\t%s\n' "$severity" "$cve" "$package" "$version" "$fixed" >> "$unexpected"
  elif ! grep -Fqx -- "$tuple" "$allowlist"; then
    printf 'Unreviewed finding (not excepted): %s\t%s\t%s\t%s\n' "$severity" "$cve" "$package" "$version" >> "$unexpected"
  fi
done < "$findings"

if [[ -s "$unexpected" ]]; then
  cat "$unexpected" >&2
  exit 1
fi

echo "All Critical/High findings exactly match the reviewed no-fix allowlist; exception valid through $expiry."
