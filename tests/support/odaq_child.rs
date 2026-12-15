//! Offline child processes for the hosted ODAQ diagnostics test.
use std::{env, fs, io::Write, path::Path, process};

fn main() {
    let args: Vec<_> = env::args().collect();
    let name = Path::new(&args[0]).file_name().unwrap().to_str().unwrap();
    let fault = env::var("FAULT").unwrap();
    match name {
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
            assert_eq!(args[4], "-y");
            assert!(args.last().unwrap().ends_with("/audio.flac"));
        }
        "python3" => assert!(args.iter().any(|arg| arg == "--odaq")),
        "reference_ssse3" => {
            if fault != name {
                fs::copy(Path::new(&args[1]).join("odaq.json"), &args[4]).unwrap();
            }
        }
        "sudo" => assert!(args.iter().any(|arg| arg.ends_with("/verify-wheel.py"))),
        _ => panic!("unexpected child"),
    }
    println!("private-{name}-stdout");
    eprintln!("private-{name}-stderr");
    if fault == name {
        process::exit(37);
    }
}
