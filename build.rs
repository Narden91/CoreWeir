use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_root() -> PathBuf {
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let p = PathBuf::from(&cuda_path);
        if p.join("bin").join("nvcc.exe").is_file() {
            return p;
        }
    }

    let default_v13_1 = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1");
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

    panic!("CUDA Toolkit (nvcc.exe) not found. Set CUDA_PATH or install CUDA 13.1.");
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

fn locate_msvc_tools() -> MsvcTools {
    let cl_tool = cc::windows_registry::find_tool("x86_64-pc-windows-msvc", "cl.exe");
    let lib_tool = cc::windows_registry::find_tool("x86_64-pc-windows-msvc", "lib.exe");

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

    // Explicit vswhere.exe fallback for Visual Studio 18 (e.g. Visual Studio\18\Community).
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

fn main() {
    println!("cargo:rerun-if-changed=cuda/coreweir_cuda.cu");
    println!("cargo:rerun-if-changed=cuda/coreweir_cuda.h");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));

    let cuda_root = find_cuda_root();
    let nvcc = cuda_root.join("bin").join("nvcc.exe");
    let cuda_lib_x64 = cuda_root.join("lib").join("x64");
    let cuda_src = manifest_dir.join("cuda").join("coreweir_cuda.cu");
    let cuda_include = manifest_dir.join("cuda");

    let msvc = locate_msvc_tools();
    let obj_path = out_dir.join("coreweir_cuda.obj");
    let lib_path = out_dir.join("coreweir_cuda.lib");

    let mut nvcc_cmd = Command::new(&nvcc);
    apply_env(&mut nvcc_cmd, &msvc.env_vars);
    nvcc_cmd.args([
        "-O3",
        "-arch=sm_120",
        "-ccbin",
        &msvc.vc_bin_dir.to_string_lossy(),
        "--allow-unsupported-compiler",
        "-Xcompiler",
        "/MD",
        "-DCW_STATIC_LIB",
        "-I",
        &cuda_include.to_string_lossy(),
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

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib_x64.display());
    println!("cargo:rustc-link-lib=static=coreweir_cuda");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=cudart_static");
    println!("cargo:rustc-link-lib=cublas");
}
