//   Copyright 2018 Egor Larionov
//
//   Licensed under the Apache License, Version 2.0 (the "License");
//   you may not use this file except in compliance with the License.
//   You may obtain a copy of the License at
//
//       http://www.apache.org/licenses/LICENSE-2.0
//
//   Unless required by applicable law or agreed to in writing, software
//   distributed under the License is distributed on an "AS IS" BASIS,
//   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//   See the License for the specific language governing permissions and
//   limitations under the License.

//! # Goals
//!
//! 1. Make this library build without external dependencies on all major platforms.
//! 2. Use all available local dependencies to build this library if any to make the build process
//!    as fast as possible. This also allows developers with optimized/personalized blas/lapack
//!    environments to use their configuration without needing to customize this build process.
//!
//! This build file is responsible for:
//!
//! 1. Finding or building the Ipopt library.
//! 2. Building the custom ipopt_cnlp interface linking to the found/built Ipopt in step 1.
//! 3. Building this Rust library and linking in all necessary dependencies.

use curl::easy::Easy;
use log::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::{env, fs};

const DOWNLOAD_CONNECT_TIMEOUT_SECS: u64 = 15;
const DOWNLOAD_MIN_BYTES_PER_SEC: u32 = 1;
const DOWNLOAD_LOW_SPEED_TIME_SECS: u64 = 30;

// Download pins. Update the release version and the corresponding checksums together.
#[cfg(unix)]
mod unix_pins {
    pub const MIN_INSTALLED_IPOPT_VERSION: &str = "3.11.9";

    #[derive(Debug)]
    pub struct TarballHashes {
        pub md5: &'static str,
        pub sha1: &'static str,
    }

    #[derive(Debug)]
    pub struct SourceRelease {
        pub version: &'static str,
        pub url_base: &'static str,
        pub hashes: TarballHashes,
    }

    pub const IPOPT_SOURCE: SourceRelease = SourceRelease {
        version: "3.12.13",
        url_base: "https://github.com/coin-or/Ipopt/archive/releases/",
        hashes: TarballHashes {
            md5: "9c054d4a4ce1b012a8ca168d9cbef6c6",
            sha1: "decf7e30acceb7cd80b6cd582ab6ea6c924ac6f9",
        },
    };

    // These pins select the COIN-OR builders. Their get scripts select the solver sources.
    pub const MUMPS: SourceRelease = SourceRelease {
        version: "1.6.2",
        url_base: "https://github.com/coin-or-tools/ThirdParty-Mumps/archive/releases/",
        hashes: TarballHashes {
            md5: "22cb30f1f79489095d290e6a27832c0e",
            sha1: "bd4c8d3f941940c509c76e9420e1523c24b3ae99",
        },
    };
    pub const METIS: SourceRelease = SourceRelease {
        version: "1.3.9",
        url_base: "https://github.com/coin-or-tools/ThirdParty-Metis/archive/releases/",
        hashes: TarballHashes {
            md5: "1811597f87787dcf996c0ae41f4416c9",
            sha1: "a2cc549be601bc78543e5cf5f21ee1438a66fd24",
        },
    };
    pub const METIS_SOURCE_DIR: &str = "metis-4.0";

    // The COIN-OR packages provide build instructions. The Netlib archive provides the Fortran.
    pub const COIN_BLAS: SourceRelease = SourceRelease {
        version: "1.4.7",
        url_base: "https://github.com/coin-or-tools/ThirdParty-Blas/archive/releases/",
        hashes: TarballHashes {
            md5: "8b1d87b992c0effa284b2889bb9796d0",
            sha1: "7ed3c0fcb42d41f1e494857ffe88e97d92d2562a",
        },
    };
    pub const COIN_LAPACK: SourceRelease = SourceRelease {
        version: "1.5.5",
        url_base: "https://github.com/coin-or-tools/ThirdParty-Lapack/archive/releases/",
        hashes: TarballHashes {
            md5: "49e69317f0cb1d994aac5b34f7d42b97",
            sha1: "afc9a0caeb1f4611a9f904fbecaacfa6149695ba",
        },
    };
    pub struct NetlibRelease {
        pub version: &'static str,
        pub url_base: &'static str,
        pub sha256: &'static str,
    }

    pub const NETLIB_LAPACK: NetlibRelease = NetlibRelease {
        version: "3.4.2",
        url_base: "https://netlib.org/lapack/",
        sha256: "60a65daaf16ec315034675942618a2230521ea7adf85eea788ee54841072faf0",
    };

    pub const PREBUILT_VERSION: &str = "3.12.10";
    pub const PREBUILT_RELEASE_SUFFIX: &str = "-1-static";
    pub const PREBUILT_URL_BASE: &str =
        "https://github.com/JuliaOpt/IpoptBuilder/releases/download/";
    // Shared-library version used by the JuliaOpt archives and system library discovery.
    pub const LIB_MAJ_VER: &str = "1";
    pub const LIB_MIN_VER: &str = "10.10";

    #[derive(Debug)]
    pub struct PrebuiltArchive {
        pub suffix: &'static str,
        pub hashes: TarballHashes,
    }

    pub const MACOS_PREBUILT: PrebuiltArchive = PrebuiltArchive {
        suffix: "x86_64-apple-darwin14-gcc8.tar.gz",
        hashes: TarballHashes {
            md5: "d092e85a0ea2d8e58ca0f42c24b8dc9e",
            sha1: "e4939dc8a118832803abe86735e4b7acd95679d2",
        },
    };
    pub const LINUX_PREBUILT: PrebuiltArchive = PrebuiltArchive {
        suffix: "x86_64-linux-gnu-gcc8.tar.gz",
        hashes: TarballHashes {
            md5: "9c406cb1b54918b56945548e64b8e9ca",
            sha1: "a940b1f70021ddbd057643a056b61228d68f26e6",
        },
    };
}

#[cfg(windows)]
mod windows_pins {
    pub const VERSION: &str = "3.13.3";
    pub const ARCHIVE_SUFFIX: &str = "win64-msvs2019-md";
    pub const URL_BASE: &str = "https://github.com/coin-or/Ipopt/releases/download/releases%2F";
    pub const SHA256: &str = "b7e54608ced9022d6700641f9a105be42f339c6b65a580a149bc62c18395a1ec";
}

#[cfg(unix)]
#[path = "build/unix.rs"]
mod platform;
#[cfg(windows)]
#[path = "build/windows.rs"]
mod platform;

type InstallMethod = fn() -> Result<LinkInfo, Error>;

fn init_logger() {
    let mut builder = env_logger::Builder::from_default_env();
    builder.format_timestamp(None).format_module_path(false);
    builder.init();
}

fn main() {
    init_logger();
    println!("cargo:rerun-if-env-changed=IPOPT_DIR");
    println!("cargo:rerun-if-env-changed=IPOPT_BUILD_METHOD");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=TBBROOT");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build");
    println!("cargo:rerun-if-changed=cnlp/CMakeLists.txt");
    println!("cargo:rerun-if-changed=cnlp/src/c_api.cpp");
    println!("cargo:rerun-if-changed=cnlp/src/c_api.h");
    println!("cargo:rerun-if-changed=cnlp/src/nlp.cpp");
    println!("cargo:rerun-if-changed=cnlp/src/nlp.hpp");

    // Explicit selection lets CI test a build method without silently falling back.
    let method = env::var("IPOPT_BUILD_METHOD").unwrap_or_else(|_| "auto".to_string());
    let link_info = if method == "auto" {
        try_automatic_install().unwrap_or_else(|message| panic!("{}", message))
    } else {
        let install = platform::install_method(&method).unwrap_or_else(|| {
            panic!(
                "Unsupported IPOPT_BUILD_METHOD {:?} on this platform",
                method
            )
        });
        install().unwrap_or_else(|err| panic!("IPOPT_BUILD_METHOD={} failed: {}", method, err))
    };
    link(build_cnlp(&link_info.include_paths), link_info)
        .expect("Failed to create bindings for Ipopt library.");
}

fn try_automatic_install() -> Result<LinkInfo, String> {
    let mut message = String::from("\n\n");
    for (description, install) in platform::AUTO_METHODS {
        match install() {
            Ok(info) => return Ok(info),
            Err(err) => {
                debug!("{description}: {err}");
                message.push_str(&format!("{description}: {err}\n\n"));
            }
        }
    }
    Err(message)
}

#[derive(Debug)]
enum Error {
    SystemLibNotFound,
    #[cfg(unix)]
    Unix(platform::InstallError),
    DownloadFailure {
        response_code: u32,
        url: String,
    },
    UrlFailure,
    IOError,
    LocalIo {
        operation: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },
    MissingCargoEnv(&'static str),
    LinkInfo {
        path: PathBuf,
        source: serde_json::Error,
    },
    HashMismatch,
}

impl Error {
    fn io_at(operation: &'static str, path: &Path, source: std::io::Error) -> Self {
        Self::LocalIo {
            operation,
            path: path.to_path_buf(),
            source,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(unix)]
            Self::Unix(err) => write!(f, "{err}"),
            Self::DownloadFailure { response_code, url } => {
                write!(f, "download from {url} returned HTTP {response_code}")
            }
            Self::LocalIo {
                operation,
                path,
                source,
            } => {
                write!(f, "{operation} {}: {source}", path.display())
            }
            Self::MissingCargoEnv(name) => write!(f, "Cargo did not set {name}"),
            Self::LinkInfo { path, source } => {
                write!(
                    f,
                    "invalid Ipopt link information at {}: {source}",
                    path.display()
                )
            }
            other => write!(f, "{other:?}"),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(_: std::io::Error) -> Error {
        Error::IOError
    }
}

impl From<curl::Error> for Error {
    fn from(_: curl::Error) -> Error {
        Error::UrlFailure
    }
}

fn download_verified_file(
    path: &Path,
    url: &str,
    verify: impl Fn(&Path) -> Result<(), Error>,
) -> Result<(), Error> {
    if verify(path).is_ok() {
        return Ok(());
    }

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or(Error::IOError)?;
    let temporary_path = path.with_file_name(format!("{file_name}.{}.tmp", std::process::id()));
    if temporary_path.exists() {
        fs::remove_file(&temporary_path)?;
    }

    info!("Downloading {}", url);
    let mut result = download_file_to_path(&temporary_path, url);
    for delay in [1, 2] {
        match result {
            Err(
                Error::UrlFailure
                | Error::DownloadFailure {
                    response_code: 429 | 500..=599,
                    ..
                },
            ) => {
                warn!("Retrying download from {} in {}s", url, delay);
                std::thread::sleep(std::time::Duration::from_secs(delay));
                result = download_file_to_path(&temporary_path, url);
            }
            _ => break,
        }
    }

    let result = result
        .and_then(|()| verify(&temporary_path))
        .and_then(|()| {
            #[cfg(target_os = "windows")]
            if path.exists() {
                fs::remove_file(path)?;
            }
            fs::rename(&temporary_path, path)?;
            Ok(())
        });
    if result.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    result
}

fn download_file_to_path(path: &Path, url: &str) -> Result<(), Error> {
    let file = File::create(path).map_err(|err| Error::io_at("create download", path, err))?;
    download_to_writer(path, url, &mut BufWriter::new(file))
}

fn download_to_writer(path: &Path, url: &str, writer: &mut impl Write) -> Result<(), Error> {
    use std::time::Duration;

    let mut easy = Easy::new();
    easy.follow_location(true)?;
    easy.connect_timeout(Duration::from_secs(DOWNLOAD_CONNECT_TIMEOUT_SECS))?;
    easy.low_speed_limit(DOWNLOAD_MIN_BYTES_PER_SEC)?;
    easy.low_speed_time(Duration::from_secs(DOWNLOAD_LOW_SPEED_TIME_SECS))?;
    easy.url(url)?;

    let mut write_error = None;
    let result = {
        let mut transfer = easy.transfer();
        transfer.write_function(|data| match writer.write_all(data) {
            Ok(()) => Ok(data.len()),
            Err(err) => {
                write_error = Some(err);
                // A short write aborts the transfer. Keep the original I/O error.
                Ok(0)
            }
        })?;
        transfer.perform()
    };
    if let Some(err) = write_error {
        return Err(Error::io_at("write download", path, err));
    }
    result.map_err(|err| {
        warn!("Download from {} failed: {}", url, err);
        Error::from(err)
    })?;
    let response_code = easy.response_code()?;
    if response_code != 200 {
        return Err(Error::DownloadFailure {
            response_code,
            url: url.to_string(),
        });
    }
    writer
        .flush()
        .map_err(|err| Error::io_at("flush download", path, err))
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn check_sha256(path: &Path, expected: &str) -> Result<(), Error> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0; 8192];
    loop {
        let length = file.read(&mut buffer)?;
        if length == 0 {
            break;
        }
        hasher.update(&buffer[..length]);
    }
    let actual = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if actual.eq_ignore_ascii_case(expected) {
        Ok(())
    } else {
        Err(Error::HashMismatch)
    }
}

fn cargo_directory(name: &'static str) -> Result<PathBuf, Error> {
    env::var_os(name)
        .map(PathBuf::from)
        .ok_or(Error::MissingCargoEnv(name))
}

fn install_key_path() -> Result<PathBuf, Error> {
    Ok(cargo_directory("OUT_DIR")?.join("ipopt_install_key"))
}

// Create Pkg-Config-like file to remember how the ipopt library was installed so we don't have to
// build it every time.
fn save_link_info(info: &LinkInfo, cache_key: Option<&str>) -> Result<(), Error> {
    let path = cargo_directory("OUT_DIR")?.join("ipopt_config.json");
    let json = serde_json::to_vec(info).map_err(|source| Error::LinkInfo {
        path: path.clone(),
        source,
    })?;
    fs::write(&path, json).map_err(|err| Error::io_at("write link information", &path, err))?;
    let key_path = install_key_path()?;
    fs::write(&key_path, cache_key.unwrap_or_default())
        .map_err(|err| Error::io_at("write install cache key", &key_path, err))
}

// Read the Pkg-Config-like file to check how the ipopt library was installed so we don't have to
// build it every time.
fn load_link_info() -> Result<LinkInfo, Error> {
    let path = cargo_directory("OUT_DIR")?.join("ipopt_config.json");
    let json = fs::read(&path).map_err(|err| Error::io_at("read link information", &path, err))?;
    serde_json::from_slice(&json).map_err(|source| Error::LinkInfo { path, source })
}

fn build_cnlp(ipopt_include_paths: &[PathBuf]) -> PathBuf {
    let ipopt_include_dirs = ipopt_include_paths
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(";");
    cmake::Config::new("cnlp")
        .define("Ipopt_INCLUDE_DIRS:STRING", ipopt_include_dirs)
        .build()
}

/// Link ipopt-sys to our cnlp api. If ipopt is provided as a dynamic lib, we need to link it here.
/// The `dynamic` flags specifies if ipopt is being linked dynamically.
fn link(cnlp_install_path: PathBuf, link_info: LinkInfo) -> Result<(), Error> {
    // Link to cnlp
    println!(
        "cargo:rustc-link-search=native={}",
        cnlp_install_path.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=ipopt_cnlp");

    // Order is important here. The most core libs should appear last.
    for path in link_info.search_paths {
        println!("cargo:rustc-link-search=native={}", path.display());
    }
    for (dep_type, lib) in link_info.libs {
        let lib_type_str = match dep_type {
            LibKind::Dynamic => "dylib",
            LibKind::Static => "static",
            LibKind::Framework => "framework",
        };
        println!("cargo:rustc-link-lib={}={}", lib_type_str, lib);
    }

    // Add the C++ standard lib for linking against CNLP.
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=dylib=c++");
    } else if !cfg!(target_os = "windows") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }

    // Generate raw bindings to CNLP interface
    let c_api_header = cnlp_install_path.join("include").join("c_api.h");

    let bindings = bindgen::builder()
        .header(c_api_header.to_str().unwrap())
        .generate()
        .expect("Unable to generate bindings!");

    let output = PathBuf::from(&env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(output.join("ipopt_cnlp.rs"))
        .expect("Couldn't write bindings!");

    Ok(())
}

/// The kind of library being linked by rustc.
#[derive(Copy, Clone, Serialize, Deserialize, Debug)]
enum LibKind {
    Dynamic,
    Static,
    Framework, // macOS specific
}

#[derive(Serialize, Deserialize, Debug)]
struct LinkInfo {
    /// Libs to link in rustc.
    libs: Vec<(LibKind, String)>,
    /// Search paths for the specified libs.
    search_paths: Vec<PathBuf>,
    /// Include directories.
    include_paths: Vec<PathBuf>,
}
