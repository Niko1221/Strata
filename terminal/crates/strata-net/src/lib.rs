pub mod rule;

use ureq::tls::TlsConfig;

/// TLS through rustls and ring (pure Rust and a little C, nothing to install), trusting the system's certificate store (the
/// bundled Mozilla roots when it has none). rustls marks the ring provider deprecated only because ring has no post-quantum key
/// exchange.
#[cfg(target_os = "linux")]
#[allow(deprecated)]
pub fn tls() -> TlsConfig {
    use std::sync::Arc;
    use ureq::tls::{Certificate, RootCerts, TlsProvider};
    let found = rustls_native_certs::load_native_certs();
    let certs: Vec<Certificate<'static>> = found
        .certs
        .iter()
        .map(|cert| Certificate::from_der(cert.as_ref()).to_owned())
        .collect();
    let roots = if certs.is_empty() {
        RootCerts::WebPki
    } else {
        RootCerts::new_with_certs(&certs)
    };
    TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(roots)
        .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .build()
}

/// TLS through the operating system (schannel on Windows, Security.framework on macOS), with its own certificate store.
#[cfg(not(target_os = "linux"))]
pub fn tls() -> TlsConfig {
    use ureq::tls::{RootCerts, TlsProvider};
    TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build()
}
