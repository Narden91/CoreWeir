use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_CUDA_ARCHS: &[&str] = &["80", "86", "89", "90", "120"];

fn resolve_gencode_args() -> Vec<String> {
    if let Ok(raw_spec) = env::var("COREWEIR_CUDA_ARCH") {
        let trimmed = raw_spec.trim();
        if !trimmed.is_empty() {
            if trimmed.eq_ignore_ascii_case("native") {
                return vec!["-arch=native".to_string()];
            }

            let mut args = Vec::new();
            let mut highest_arch: Option<(u32, String)> = None;
            let mut has_explicit_ptx = false;

            for tok in trimmed
                .split([';', ',', ' '])
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let lower = tok.to_ascii_lowercase();
                if let Some(comp) = lower.strip_prefix("compute_") {
                    assert!(
                        !comp.is_empty() && comp.chars().all(|c| c.is_ascii_alphanumeric()),
                        "Invalid COREWEIR_CUDA_ARCH token '{tok}'"
                    );
                    args.push("-gencode".to_string());
                    args.push(format!("arch=compute_{comp},code=compute_{comp}"));
                    has_explicit_ptx = true;
                } else {
                    let arch = lower.strip_prefix("sm_").unwrap_or(&lower);
                    assert!(
                        !arch.is_empty() && arch.chars().all(|c| c.is_ascii_alphanumeric()),
                        "Invalid COREWEIR_CUDA_ARCH token '{tok}'"
                    );
                    args.push("-gencode".to_string());
                    args.push(format!("arch=compute_{arch},code=sm_{arch}"));

                    let digits: String = arch.chars().take_while(|c| c.is_ascii_digit()).collect();
                    if let Ok(num) = digits.parse::<u32>() {
                        if highest_arch.as_ref().is_none_or(|(prev, _)| num >= *prev) {
                            highest_arch = Some((num, arch.to_string()));
                        }
                    }
                }
            }

            assert!(
                !args.is_empty(),
                "COREWEIR_CUDA_ARCH='{raw_spec}' produced zero -gencode targets"
            );

            if !has_explicit_ptx {
                if let Some((_, max_arch)) = highest_arch {
                    args.push("-gencode".to_string());
                    args.push(format!("arch=compute_{max_arch},code=compute_{max_arch}"));
                }
            }
            return args;
        }
    }

    let mut args = Vec::with_capacity((DEFAULT_CUDA_ARCHS.len() + 1) * 2);
    for arch in DEFAULT_CUDA_ARCHS {
        args.push("-gencode".to_string());
        args.push(format!("arch=compute_{arch},code=sm_{arch}"));
    }
    let newest = DEFAULT_CUDA_ARCHS
        .last()
        .expect("DEFAULT_CUDA_ARCHS is non-empty");
    args.push("-gencode".to_string());
    args.push(format!("arch=compute_{newest},code=compute_{newest}"));
    args
}

fn find_cuda_root_windows() -> PathBuf {
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(cuda_path) = env::var(var) {
            let p = PathBuf::from(&cuda_path);
            if p.join("bin").join("nvcc.exe").is_file() {
                return p;
            }
        }
    }

    let default_v13_1 =
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1");
    if default_v13_1.join("bin").join("nvcc.exe").is_file() {
        return default_v13_1;
    }

    let cuda_base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if let Ok(entries) = std::fs::read_dir(cuda_base) {
        let mut candidates: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.join("bin").join("nvcc.exe").is_file())
            .collect();
        candidates.sort();
        if let Some(latest) = candidates.pop() {
            return latest;
        }
    }

    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            let nvcc = dir.join("nvcc.exe");
            if nvcc.is_file() {
                if let Some(root) = dir.parent() {
                    return root.to_path_buf();
                }
            }
        }
    }

    panic!(
        "CUDA Toolkit (nvcc.exe) not found. Set CUDA_PATH, install CUDA 12.4+ (13.1+ recommended), or build without `--features cuda`."
    );
}

fn find_vs_via_vswhere() -> Option<PathBuf> {
    let program_files_x86 =
        env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".to_string());
    let vswhere = PathBuf::from(program_files_x86)
        .join("Microsoft Visual Studio")
        .join("Installer")
        .join("vswhere.exe");
    if !vswhere.is_file() {
        return None;
    }

    let out = Command::new(&vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let path_str = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if path_str.is_empty() {
        return None;
    }
    Some(PathBuf::from(path_str))
}

struct MsvcTools {
    vc_bin_dir: PathBuf,
    lib_exe: PathBuf,
    env_vars: Vec<(String, String)>,
}

fn capture_vcvars_env(vcvars64: &Path) -> Vec<(String, String)> {
    let out = Command::new("cmd.exe")
        .args([
            "/d",
            "/c",
            &format!("call \"{}\" >nul && set", vcvars64.display()),
        ])
        .output()
        .unwrap_or_else(|e| panic!("Failed to run {}: {e}", vcvars64.display()));

    if !out.status.success() {
        panic!(
            "vcvars64.bat failed ({}): {}",
            vcvars64.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut vars = Vec::new();
    for line in stdout.lines() {
        if let Some((k, v)) = line.split_once('=') {
            vars.push((k.to_string(), v.to_string()));
        }
    }
    vars
}

fn locate_msvc_tools(target_triple: &str) -> MsvcTools {
    let cl_tool = cc::windows_registry::find_tool(target_triple, "cl.exe");
    let lib_tool = cc::windows_registry::find_tool(target_triple, "lib.exe");

    if let (Some(cl), Some(lib)) = (cl_tool, lib_tool) {
        let vc_bin_dir = cl
            .path()
            .parent()
            .expect("cl.exe must have a parent directory")
            .to_path_buf();
        let env_vars = cl
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.to_string_lossy().into_owned(),
                )
            })
            .collect();
        return MsvcTools {
            vc_bin_dir,
            lib_exe: lib.path().to_path_buf(),
            env_vars,
        };
    }

    let vs_root = find_vs_via_vswhere()
        .or_else(|| {
            let p = PathBuf::from(r"C:\Program Files\Microsoft Visual Studio\18\Community");
            p.is_dir().then_some(p)
        })
        .expect("MSVC build tools not found via cc::windows_registry or vswhere.exe");

    let msvc_tools_dir = vs_root.join("VC").join("Tools").join("MSVC");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&msvc_tools_dir)
        .unwrap_or_else(|e| panic!("Cannot read {}: {e}", msvc_tools_dir.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            let bin = p.join("bin").join("Hostx64").join("x64");
            bin.join("cl.exe").is_file() && bin.join("lib.exe").is_file()
        })
        .collect();
    versions.sort();
    let msvc_ver_dir = versions.pop().unwrap_or_else(|| {
        panic!(
            "No x64 MSVC toolchain found under {}",
            msvc_tools_dir.display()
        )
    });
    let vc_bin_dir = msvc_ver_dir.join("bin").join("Hostx64").join("x64");
    let lib_exe = vc_bin_dir.join("lib.exe");

    let vcvars64 = vs_root
        .join("VC")
        .join("Auxiliary")
        .join("Build")
        .join("vcvars64.bat");
    let env_vars = if vcvars64.is_file() {
        capture_vcvars_env(&vcvars64)
    } else {
        Vec::new()
    };

    MsvcTools {
        vc_bin_dir,
        lib_exe,
        env_vars,
    }
}

fn apply_env(cmd: &mut Command, vars: &[(String, String)]) {
    for (k, v) in vars {
        cmd.env(k, v);
    }
}

fn resolve_target_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    out_dir.ancestors().nth(3).map(Path::to_path_buf)
}

fn build_cuda_windows(
    target_triple: &str,
    out_dir: &Path,
    manifest_dir: &Path,
    gencode_args: &[String],
) {
    let cuda_root = find_cuda_root_windows();
    let nvcc = cuda_root.join("bin").join("nvcc.exe");
    let cuda_lib_x64 = cuda_root.join("lib").join("x64");
    let cuda_src = manifest_dir.join("cuda").join("coreweir_cuda.cu");
    let cuda_include = manifest_dir.join("cuda");
    let cw_include = manifest_dir.join("include");

    let msvc = locate_msvc_tools(target_triple);
    let obj_path = out_dir.join("coreweir_cuda.obj");
    let lib_path = out_dir.join("coreweir_cuda.lib");

    let mut nvcc_cmd = Command::new(&nvcc);
    apply_env(&mut nvcc_cmd, &msvc.env_vars);
    nvcc_cmd.arg("-O3");
    nvcc_cmd.args(gencode_args);
    let host_ccbin = env::var("CUDAHOSTCXX")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| msvc.vc_bin_dir.to_string_lossy().into_owned());
    nvcc_cmd.args([
        "-ccbin",
        &host_ccbin,
        "--allow-unsupported-compiler",
        "-Xcompiler",
        "/MD",
        "-I",
        &cuda_include.to_string_lossy(),
        "-I",
        &cw_include.to_string_lossy(),
        "-c",
        &cuda_src.to_string_lossy(),
        "-o",
        &obj_path.to_string_lossy(),
    ]);

    let nvcc_out = nvcc_cmd
        .output()
        .unwrap_or_else(|e| panic!("Failed to launch nvcc ({}): {e}", nvcc.display()));
    if !nvcc_out.status.success() {
        panic!(
            "nvcc failed (status {:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            nvcc_out.status.code(),
            String::from_utf8_lossy(&nvcc_out.stdout),
            String::from_utf8_lossy(&nvcc_out.stderr)
        );
    }

    let _ = std::fs::remove_file(&lib_path);
    let mut lib_cmd = Command::new(&msvc.lib_exe);
    apply_env(&mut lib_cmd, &msvc.env_vars);
    lib_cmd.args([
        "/NOLOGO",
        &format!("/OUT:{}", lib_path.display()),
        &obj_path.to_string_lossy(),
    ]);
    let lib_out = lib_cmd
        .output()
        .unwrap_or_else(|e| panic!("Failed to launch lib.exe ({}): {e}", msvc.lib_exe.display()));
    if !lib_out.status.success() {
        panic!(
            "lib.exe failed (status {:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            lib_out.status.code(),
            String::from_utf8_lossy(&lib_out.stdout),
            String::from_utf8_lossy(&lib_out.stderr)
        );
    }

    let shared_dir = out_dir.join("shared");
    std::fs::create_dir_all(&shared_dir)
        .unwrap_or_else(|e| panic!("Failed to create {}: {e}", shared_dir.display()));
    let shared_dll = shared_dir.join("coreweir_cuda.dll");
    let shared_implib = shared_dir.join("coreweir_cuda_dll.lib");
    let _ = std::fs::remove_file(&shared_dll);
    let _ = std::fs::remove_file(&shared_implib);

    let mut shared_cmd = Command::new(&nvcc);
    apply_env(&mut shared_cmd, &msvc.env_vars);
    shared_cmd.arg("-O3");
    shared_cmd.args(gencode_args);
    shared_cmd.args([
        "--shared",
        "-DCW_BUILD_DLL",
        "-ccbin",
        &host_ccbin,
        "--allow-unsupported-compiler",
        "-Xcompiler",
        "/MD",
        "-I",
        &cuda_include.to_string_lossy(),
        "-I",
        &cw_include.to_string_lossy(),
        "-L",
        &cuda_lib_x64.to_string_lossy(),
        &cuda_src.to_string_lossy(),
        "-o",
        &shared_dll.to_string_lossy(),
        "-Xlinker",
        &format!("/IMPLIB:{}", shared_implib.display()),
        "-lcuda",
        "-lcublas",
        "-lcudart_static",
    ]);

    let shared_out = shared_cmd
        .output()
        .unwrap_or_else(|e| panic!("Failed to launch nvcc shared ({}): {e}", nvcc.display()));
    if !shared_out.status.success() {
        panic!(
            "nvcc shared build failed (status {:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            shared_out.status.code(),
            String::from_utf8_lossy(&shared_out.stdout),
            String::from_utf8_lossy(&shared_out.stderr)
        );
    }

    let mut exported_shared = shared_dll.clone();
    if let Some(profile_dir) = resolve_target_profile_dir(out_dir) {
        if profile_dir.is_dir() {
            let dest_dll = profile_dir.join("coreweir_cuda.dll");
            std::fs::copy(&shared_dll, &dest_dll).unwrap_or_else(|e| {
                panic!(
                    "Failed to copy {} to {}: {e}",
                    shared_dll.display(),
                    dest_dll.display()
                )
            });
            exported_shared = dest_dll;
        }
    }

    println!("cargo:rustc-env=COREWEIR_SHARED_LIB={}", exported_shared.display());
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib_x64.display());
    println!("cargo:rustc-link-lib=static=coreweir_cuda");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=cudart_static");
    println!("cargo:rustc-link-lib=cublas");
}

fn find_cuda_root_unix() -> PathBuf {
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Ok(cuda_path) = env::var(var) {
            let p = PathBuf::from(&cuda_path);
            if p.join("bin").join("nvcc").is_file() {
                return p;
            }
        }
    }

    let usr_local_cuda = PathBuf::from("/usr/local/cuda");
    if usr_local_cuda.join("bin").join("nvcc").is_file() {
        return usr_local_cuda;
    }

    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        let mut candidates: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("cuda-"))
                    && p.join("bin").join("nvcc").is_file()
            })
            .collect();
        candidates.sort();
        if let Some(latest) = candidates.pop() {
            return latest;
        }
    }

    let opt_cuda = PathBuf::from("/opt/cuda");
    if opt_cuda.join("bin").join("nvcc").is_file() {
        return opt_cuda;
    }

    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            let nvcc = dir.join("nvcc");
            if nvcc.is_file() {
                if let Some(root) = dir.parent() {
                    return root.to_path_buf();
                }
            }
        }
    }

    panic!(
        "CUDA Toolkit (nvcc) not found. Set CUDA_PATH, install CUDA Toolkit 12.4+ (13.1+ recommended), or build without `--features cuda`."
    );
}

fn build_cuda_unix(
    target_os: &str,
    out_dir: &Path,
    manifest_dir: &Path,
    gencode_args: &[String],
) {
    let cuda_root = find_cuda_root_unix();
    let nvcc = cuda_root.join("bin").join("nvcc");
    let cuda_src = manifest_dir.join("cuda").join("coreweir_cuda.cu");
    let cuda_include = manifest_dir.join("cuda");
    let cw_include = manifest_dir.join("include");

    let obj_path = out_dir.join("coreweir_cuda.o");
    let lib_path = out_dir.join("libcoreweir_cuda.a");

    let mut nvcc_cmd = Command::new(&nvcc);
    nvcc_cmd.arg("-O3");
    nvcc_cmd.args(gencode_args);
    if let Ok(host_cxx) = env::var("CUDAHOSTCXX") {
        if !host_cxx.trim().is_empty() {
            nvcc_cmd.args(["-ccbin", host_cxx.trim()]);
        }
    }
    nvcc_cmd.args([
        "-Xcompiler",
        "-fPIC",
        "-I",
        &cuda_include.to_string_lossy(),
        "-I",
        &cw_include.to_string_lossy(),
        "-c",
        &cuda_src.to_string_lossy(),
        "-o",
        &obj_path.to_string_lossy(),
    ]);

    let nvcc_out = nvcc_cmd
        .output()
        .unwrap_or_else(|e| panic!("Failed to launch nvcc ({}): {e}", nvcc.display()));
    if !nvcc_out.status.success() {
        panic!(
            "nvcc failed (status {:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            nvcc_out.status.code(),
            String::from_utf8_lossy(&nvcc_out.stdout),
            String::from_utf8_lossy(&nvcc_out.stderr)
        );
    }

    let _ = std::fs::remove_file(&lib_path);
    let ar_bin = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ar_out = Command::new(&ar_bin)
        .args([
            "rcs",
            &lib_path.to_string_lossy(),
            &obj_path.to_string_lossy(),
        ])
        .output()
        .unwrap_or_else(|e| panic!("Failed to launch {ar_bin}: {e}"));
    if !ar_out.status.success() {
        panic!(
            "{ar_bin} failed (status {:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            ar_out.status.code(),
            String::from_utf8_lossy(&ar_out.stdout),
            String::from_utf8_lossy(&ar_out.stderr)
        );
    }

    let search_candidates = [
        cuda_root.join("lib64"),
        cuda_root.join("targets").join("x86_64-linux").join("lib"),
        cuda_root.join("targets").join("sbsa-linux").join("lib"),
        cuda_root.join("lib"),
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
        PathBuf::from("/usr/lib/aarch64-linux-gnu"),
        PathBuf::from("/usr/lib64"),
        cuda_root.join("lib64").join("stubs"),
    ];
    let existing_lib_dirs: Vec<PathBuf> = search_candidates
        .into_iter()
        .filter(|dir| dir.is_dir())
        .collect();

    let shared_dir = out_dir.join("shared");
    std::fs::create_dir_all(&shared_dir)
        .unwrap_or_else(|e| panic!("Failed to create {}: {e}", shared_dir.display()));
    let shared_name = if target_os == "macos" {
        "libcoreweir_cuda.dylib"
    } else {
        "libcoreweir_cuda.so"
    };
    let shared_so = shared_dir.join(shared_name);
    let _ = std::fs::remove_file(&shared_so);

    let mut shared_cmd = Command::new(&nvcc);
    shared_cmd.arg("-O3");
    shared_cmd.args(gencode_args);
    if let Ok(host_cxx) = env::var("CUDAHOSTCXX") {
        if !host_cxx.trim().is_empty() {
            shared_cmd.args(["-ccbin", host_cxx.trim()]);
        }
    }
    shared_cmd.args([
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-DCW_BUILD_DLL",
        "-I",
        &cuda_include.to_string_lossy(),
        "-I",
        &cw_include.to_string_lossy(),
    ]);
    for dir in &existing_lib_dirs {
        shared_cmd.args(["-L", &dir.to_string_lossy()]);
    }
    shared_cmd.args([
        &cuda_src.to_string_lossy(),
        "-o",
        &shared_so.to_string_lossy(),
        "-lcuda",
        "-lcublas",
        "-lcudart_static",
    ]);
    if target_os == "linux" {
        shared_cmd.args(["-lstdc++", "-ldl", "-lpthread", "-lrt"]);
    } else if target_os == "macos" {
        shared_cmd.arg("-lc++");
    }

    let shared_out = shared_cmd
        .output()
        .unwrap_or_else(|e| panic!("Failed to launch nvcc shared ({}): {e}", nvcc.display()));
    if !shared_out.status.success() {
        panic!(
            "nvcc shared build failed (status {:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            shared_out.status.code(),
            String::from_utf8_lossy(&shared_out.stdout),
            String::from_utf8_lossy(&shared_out.stderr)
        );
    }

    let mut exported_shared = shared_so.clone();
    if let Some(profile_dir) = resolve_target_profile_dir(out_dir) {
        if profile_dir.is_dir() {
            let dest_so = profile_dir.join(shared_name);
            std::fs::copy(&shared_so, &dest_so).unwrap_or_else(|e| {
                panic!(
                    "Failed to copy {} to {}: {e}",
                    shared_so.display(),
                    dest_so.display()
                )
            });
            exported_shared = dest_so;
        }
    }

    println!("cargo:rustc-env=COREWEIR_SHARED_LIB={}", exported_shared.display());
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    for dir in &existing_lib_dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }

    println!("cargo:rustc-link-lib=static=coreweir_cuda");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=cudart_static");
    println!("cargo:rustc-link-lib=cublas");
    if target_os == "linux" {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=rt");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-lib=c++");
    }
}

fn main() {
    println!("cargo:rerun-if-changed=cuda/coreweir_cuda.cu");
    println!("cargo:rerun-if-changed=cuda/coreweir_cuda.h");
    println!("cargo:rerun-if-changed=cuda/coreweir_kernels.cuh");
    println!("cargo:rerun-if-changed=include/coreweir.h");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=COREWEIR_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDAHOSTCXX");
    println!("cargo:rerun-if-env-changed=AR");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_triple =
        env::var("TARGET").unwrap_or_else(|_| "x86_64-pc-windows-msvc".to_string());
    let gencode_args = resolve_gencode_args();

    if target_os == "windows" {
        build_cuda_windows(&target_triple, &out_dir, &manifest_dir, &gencode_args);
    } else {
        build_cuda_unix(&target_os, &out_dir, &manifest_dir, &gencode_args);
    }
}
