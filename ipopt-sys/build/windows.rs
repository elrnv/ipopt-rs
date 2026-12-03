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

use crate::windows_pins::*;
use crate::{
    check_sha256, download_verified_file, load_link_info, save_link_info, Error, InstallMethod,
    LibKind, LinkInfo,
};
use log::*;
use std::env;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

pub(super) const AUTO_METHODS: &[(&str, InstallMethod)] = &[
    ("Failed to find Ipopt using IPOPT_DIR", try_windows_install),
    (
        "Failed to download and install Ipopt binaries",
        download_and_install_prebuilt_binary,
    ),
];

pub(super) fn install_method(method: &str) -> Option<InstallMethod> {
    Some(match method {
        "installed" => try_windows_install,
        "prebuilt" => download_and_install_prebuilt_binary,
        _ => return None,
    })
}

fn ipopt_header_path(root: &Path) -> Option<PathBuf> {
    [
        root.join("include")
            .join("coin")
            .join("IpIpoptApplication.hpp"),
        root.join("include")
            .join("coin-or")
            .join("IpIpoptApplication.hpp"),
        root.join("include").join("IpIpoptApplication.hpp"),
    ]
    .iter()
    .find(|path| path.exists())
    .cloned()
}

fn try_windows_install() -> Result<LinkInfo, Error> {
    let root = env::var_os("IPOPT_DIR")
        .map(PathBuf::from)
        .ok_or(Error::SystemLibNotFound)?;
    let _header = ipopt_header_path(&root).ok_or(Error::SystemLibNotFound)?;
    let lib_dir = root.join("lib");
    let import_libraries = [lib_dir.join("ipopt.dll.lib"), lib_dir.join("ipopt.lib")];
    let import_library = import_libraries
        .iter()
        .find(|path| path.exists())
        .ok_or(Error::SystemLibNotFound)?;

    let include_dir = root.join("include");

    info!(
        "Using Ipopt installation at {} with import library {}",
        root.display(),
        import_library.display()
    );

    save_link_info(
        &LinkInfo {
            libs: vec![(LibKind::Dynamic, "ipopt".to_string())],
            search_paths: vec![stage_windows_import_library(import_library)?, lib_dir],
            include_paths: vec![include_dir],
        },
        None,
    )?;

    Ok(load_link_info()?)
}

fn download_and_install_prebuilt_binary() -> Result<LinkInfo, Error> {
    info!("Download and install the official MSVC Ipopt binary");

    let crate_dir = PathBuf::from(&env::var("CARGO_MANIFEST_DIR").unwrap());
    let download_dir = crate_dir
        .join("target")
        .join(format!("ipopt-{}-binaries", VERSION));
    fs::create_dir_all(&download_dir)?;

    let archive_name = format!("Ipopt-{}-{}.zip", VERSION, ARCHIVE_SUFFIX);
    let binary_url = format!("{}{}/{}", URL_BASE, VERSION, archive_name);
    let archive_path = download_dir.join(archive_name);
    download_verified_file(&archive_path, &binary_url, |path| {
        check_sha256(path, SHA256)
    })?;

    // Keep extraction local to this build. A refreshed archive or an interrupted unzip
    // must be extracted again even when the release version is unchanged.
    let install_dir = PathBuf::from(&env::var("OUT_DIR").unwrap());
    let source_root = install_dir.join("ipopt-archive").join(SHA256);
    let extracted = source_root.join(".extracted");
    if !extracted.exists() {
        if source_root.exists() {
            fs::remove_dir_all(&source_root)?;
        }
        fs::create_dir_all(&source_root)?;
        extract_zip(&archive_path, &source_root)?;
        File::create(extracted)?;
    }
    let source_include = find_directory(&source_root, "include").ok_or(Error::SystemLibNotFound)?;
    let source_lib = find_file(&source_root, "ipopt.dll.lib")
        .or_else(|| find_file(&source_root, "ipopt.lib"))
        .ok_or(Error::SystemLibNotFound)?;
    let source_dll = find_file(&source_root, "ipopt.dll")
        .or_else(|| find_file(&source_root, "ipopt-3.dll"))
        .ok_or(Error::SystemLibNotFound)?;
    let source_bin = source_dll.parent().ok_or(Error::SystemLibNotFound)?;

    let install_include = install_dir.join("include");
    let install_lib = install_dir.join("lib");
    let install_bin = install_dir.join("bin");
    fs::create_dir_all(&install_include)?;
    fs::create_dir_all(&install_lib)?;
    fs::create_dir_all(&install_bin)?;
    copy_directory_contents(&source_include, &install_include)?;
    fs::copy(&source_lib, install_lib.join("ipopt.lib"))?;
    copy_windows_runtime_dlls(source_bin, &install_bin)?;

    // Keep the downloaded runtime available to executables launched directly.
    copy_runtime_to_profile(source_bin)?;

    let link_info = LinkInfo {
        libs: vec![(LibKind::Dynamic, "ipopt".to_string())],
        // Cargo adds native search paths under OUT_DIR to PATH for cargo test and cargo run.
        search_paths: vec![install_lib, install_bin],
        include_paths: vec![install_dir.join("include")],
    };
    save_link_info(&link_info, None)?;
    Ok(link_info)
}

fn stage_windows_import_library(source: &Path) -> Result<PathBuf, Error> {
    let destination_dir = PathBuf::from(&env::var("OUT_DIR").unwrap()).join("lib");
    fs::create_dir_all(&destination_dir)?;
    fs::copy(source, destination_dir.join("ipopt.lib"))?;
    Ok(destination_dir)
}

fn extract_zip(archive_path: &Path, destination: &Path) -> Result<(), Error> {
    let file = File::open(archive_path)?;
    let mut archive = zip::ZipArchive::new(file).map_err(|_| Error::IOError)?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).map_err(|_| Error::IOError)?;
        let relative = entry.mangled_name();
        let output = destination.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&output)?;
        } else {
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut file = File::create(output)?;
            std::io::copy(&mut entry, &mut file)?;
        }
    }
    Ok(())
}

fn find_file(root: &Path, name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.file_name().and_then(|value| value.to_str()) == Some(name) {
            return Some(path);
        }
        if path.is_dir() {
            if let Some(found) = find_file(&path, name) {
                return Some(found);
            }
        }
    }
    None
}

fn find_directory(root: &Path, name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.file_name().and_then(|value| value.to_str()) == Some(name) {
            return Some(path);
        }
        if path.is_dir() {
            if let Some(found) = find_directory(&path, name) {
                return Some(found);
            }
        }
    }
    None
}

fn copy_directory_contents(source: &Path, destination: &Path) -> Result<(), Error> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        if source_path.is_dir() {
            fs::create_dir_all(&destination_path)?;
            copy_directory_contents(&source_path, &destination_path)?;
        } else {
            fs::copy(source_path, destination_path)?;
        }
    }
    Ok(())
}

fn copy_windows_runtime_dlls(source: &Path, destination: &Path) -> Result<(), Error> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let source_path = entry.path();
        if source_path.is_file()
            && source_path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("dll"))
        {
            fs::copy(source_path, destination.join(entry.file_name()))?;
        }
    }
    Ok(())
}

fn copy_runtime_to_profile(source_bin: &Path) -> Result<(), Error> {
    let out_dir = PathBuf::from(&env::var("OUT_DIR").unwrap());
    let profile_dir = out_dir
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .ok_or(Error::SystemLibNotFound)?;
    copy_windows_runtime_dlls(source_bin, profile_dir)?;
    let deps_dir = profile_dir.join("deps");
    copy_windows_runtime_dlls(source_bin, &deps_dir)?;
    Ok(())
}
