use std::env;
use std::fs;
use std::path::Path;
use verifyzimtohrli::synthetic::{generate, validate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let destination = match args.as_slice() {
        [command] if command == "check" => None,
        [command, directory] if command == "export" => Some(Path::new(directory)),
        _ => return Err("usage: synthetic check | synthetic export NEW_DIRECTORY".into()),
    };
    let pairs = generate()?;
    validate(&pairs)?;
    if let Some(dir) = destination {
        fs::create_dir(dir)?;
        for pair in &pairs {
            let name = dir.join(format!("{}.json", pair.id));
            serde_json::to_writer(fs::File::create_new(name)?, &pair.fixture)?;
        }
    }
    println!("{} distinct synthetic inputs verified, scores UNMEASURED", pairs.len());
    Ok(())
}
