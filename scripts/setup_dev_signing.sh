#!/bin/bash
# Create/import/trust a stable local self-signed code-signing certificate "Skydive-Agent Dev".
#
# Why: macOS TCC ties app permissions (Screen Recording / Accessibility / Microphone) to the app's
# code-signing identity. Ad-hoc signing (`codesign -s -`) derives the designated requirement from
# the cdhash, which changes on every rebuild -> TCC treats the new build as a different app and the
# user must re-grant. A fixed self-signed certificate keeps the designated requirement stable
# (`identifier "ai.miniskydive.app" and certificate leaf = H"..."`), so grants survive rebuilds.
#
# Idempotent: exits 0 immediately if a valid "Skydive-Agent Dev" identity already exists.
set -uo pipefail

CERT_NAME="Skydive-Agent Dev"
KEYCHAIN="$HOME/Library/Keychains/login.keychain-db"
P12_PASS="skydive-dev"

have_valid_identity() {
  /usr/bin/security find-identity -v -p codesigning "$KEYCHAIN" 2>/dev/null | grep -q "\"$CERT_NAME\""
}

if have_valid_identity; then
  echo "[OK] valid code-signing identity already present: $CERT_NAME"
  exit 0
fi

# Certificate may exist but be untrusted (e.g. imported without trust settings): trust it.
if /usr/bin/security find-certificate -c "$CERT_NAME" "$KEYCHAIN" >/dev/null 2>&1; then
  TMP_TRY="$(mktemp -d "${TMPDIR:-/tmp}/skydive-cert.XXXXXX")"
  trap 'rm -rf "$TMP_TRY"' EXIT
  /usr/bin/security find-certificate -c "$CERT_NAME" -p "$KEYCHAIN" > "$TMP_TRY/cert.pem" 2>/dev/null
  /usr/bin/security add-trusted-cert -r trustRoot -p codeSign -k "$KEYCHAIN" "$TMP_TRY/cert.pem" >/dev/null 2>&1 || true
  if have_valid_identity; then
    echo "[OK] trusted existing code-signing certificate: $CERT_NAME"
    exit 0
  fi
  echo "[ERR] '$CERT_NAME' exists in keychain but is not a usable code-signing identity (missing private key or trust)" >&2
  exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/skydive-cert.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/req.cnf" <<'EOF'
[ req ]
distinguished_name = dn
x509_extensions = ext
prompt = no

[ dn ]
CN = Skydive-Agent Dev

[ ext ]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
EOF

/usr/bin/openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout "$TMP/key.pem" -out "$TMP/cert.pem" -days 3650 -config "$TMP/req.cnf" >/dev/null 2>&1 \
  || { echo "[ERR] openssl req failed" >&2; exit 1; }

# NOTE: macOS `security import` rejects empty-password PKCS12 from LibreSSL ("MAC verification failed"),
# so use a local-only password for the transient p12 file.
/usr/bin/openssl pkcs12 -export -inkey "$TMP/key.pem" -in "$TMP/cert.pem" -out "$TMP/dev.p12" \
  -passout "pass:$P12_PASS" -name "$CERT_NAME" >/dev/null 2>&1 \
  || { echo "[ERR] openssl pkcs12 export failed" >&2; exit 1; }

# -A lets codesign/security use the key without interactive keychain prompts during unattended builds.
/usr/bin/security import "$TMP/dev.p12" -k "$KEYCHAIN" -P "$P12_PASS" \
  -T /usr/bin/codesign -T /usr/bin/security -A >/dev/null 2>&1 \
  || { echo "[ERR] keychain import failed" >&2; exit 1; }

/usr/bin/security add-trusted-cert -r trustRoot -p codeSign -k "$KEYCHAIN" "$TMP/cert.pem" >/dev/null 2>&1 \
  || { echo "[ERR] add-trusted-cert failed" >&2; exit 1; }

if have_valid_identity; then
  echo "[OK] created and trusted code-signing identity: $CERT_NAME"
  exit 0
fi
echo "[ERR] certificate created but identity is not valid for code signing" >&2
exit 1
