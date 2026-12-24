//! Offline child processes for the hosted ODAQ diagnostics test.
use std::{env, fs, io::{Read, Write}, path::Path, process};

fn main() {
    let args: Vec<_> = env::args().collect();
    let name = Path::new(&args[0]).file_name().unwrap().to_str().unwrap();
    let fault = env::var("FAULT").unwrap();
    match name {
        "id" => return println!("1000"),
        // Downloads succeed and fetch nothing; the test plants its own files.
        "curl" => return,
        "uv" => return println!("."),
        "docker" if args.iter().any(|s| s == "/usr/bin/head") => {
            if let Some(file) = args.last().unwrap().strip_prefix("/input/")
                && Path::new("blind-input").join(file).is_file()
            {
                return print!("x");
            }
            eprintln!("unavailable");
            process::exit(1);
        }
        "docker" => {
            assert!(args.iter().any(|s| s == "/output/torch.pending"));
            for name in ["torch.pending", "torch.pending.calls.json", "torch.pending.installed.json"] {
                fs::copy(Path::new("observer").join(name), Path::new("blind-output").join(name)).unwrap();
            }
            return;
        }
        "ffmpeg" if args[1] == "-version" => {
            println!("ffmpeg version control");
            for lib in ["libavcodec", "libavformat", "libavutil", "libswresample"] {
                println!("{lib} 1");
            }
            return;
        }
        "ffmpeg" if args[4] == "-i" && args[5] == "-" => {
            // The offline fixture first checks a direct conversion against the
            // two-pass result. Return one silent stereo frame to reach decode().
            let wav = b"RIFF\x28\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0\x80\xbb\0\0\
                        \0\xee\x02\0\x04\0\x10\0data\x04\0\0\0\0\0\0\0";
            std::io::stdout().write_all(wav).unwrap();
            return;
        }
        "ffmpeg" => {
            assert!(args.iter().any(|a| a == "-xerror"));
            assert!(args.windows(2).any(|w| {
                w[0] == "-err_detect" && w[1] == "+crccheck+bitstream+buffer+explode"
            }));
            assert!(args.iter().any(|a| a == "-y"));
            assert!(args.last().unwrap().ends_with("/audio.flac"));
        }
        "python3" => assert!(args.iter().any(|arg| arg == "--odaq")),
        "reference_ssse3" => {
            if fault != name {
                fs::copy(Path::new(&args[1]).join("odaq.json"), &args[4]).unwrap();
            }
        }
        "python" => {
            assert!(args[2].ends_with("observe_ranks.py"));
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input).unwrap();
            assert!(!input.contains("private"));
            eprintln!("private-observer-stderr");
            if fault == name {
                println!("private-observer-stdout");
                fs::write("observer-exit", "37").unwrap();
                process::exit(37);
            }
            println!("[0.5,-0.5]");
            return;
        }
        _ => panic!("unexpected child"),
    }
    println!("private-{name}-stdout");
    eprintln!("private-{name}-stderr");
    if fault == name {
        process::exit(37);
    }
}
