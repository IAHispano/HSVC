//! Safe, data-only PyTorch `.pth` (ZIP + pickle) checkpoint reader for HSVC.
//!
//! Reads unmodified Python `torch.save` HSVC generator and reference-encoder checkpoints
//! without invoking a Python interpreter or arbitrary pickle reducers.

use anyhow::{Context, Result, bail, ensure};
use byteorder::{BigEndian, LittleEndian as Le, ReadBytesExt};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, Read};
use std::path::Path;
use tch::{Device, Kind, Tensor};
use zip::ZipArchive;

pub type Weights = BTreeMap<String, Tensor>;

#[derive(Debug)]
pub struct Checkpoint {
    pub meta: Value,
    pub weights: Weights,
}

const MAX_STORAGE: usize = 1024 * 1024 * 1024;
const MAX_CHECKPOINT: usize = 4 * MAX_STORAGE;

const TYPES: &[(Kind, &str)] = &[
    (Kind::Float, "FloatStorage"),
    (Kind::Half, "HalfStorage"),
    (Kind::BFloat16, "BFloat16Storage"),
    (Kind::Double, "DoubleStorage"),
    (Kind::Int64, "LongStorage"),
    (Kind::Int, "IntStorage"),
    (Kind::Int16, "ShortStorage"),
    (Kind::Int8, "CharStorage"),
    (Kind::Uint8, "ByteStorage"),
    (Kind::Bool, "BoolStorage"),
];

type Id = usize;

#[derive(Debug)]
enum Node {
    Scalar(Value),
    Global(String),
    Seq(Vec<Id>),
    Dict(BTreeMap<String, Id>),
    Tensor(Id),
    Storage(Id),
}

struct Tree {
    nodes: Vec<Node>,
    root: Id,
}

impl Tree {
    fn get(&self, id: Id) -> &Node {
        &self.nodes[id]
    }
    fn dict(&self, id: Id) -> Result<&BTreeMap<String, Id>> {
        match self.get(id) {
            Node::Dict(m) => Ok(m),
            _ => bail!("expected a dictionary in checkpoint"),
        }
    }
    fn seq(&self, id: Id) -> Result<&[Id]> {
        match self.get(id) {
            Node::Seq(s) => Ok(s),
            _ => bail!("expected a sequence in checkpoint"),
        }
    }
    fn int(&self, id: Id) -> Result<i64> {
        match self.get(id) {
            Node::Scalar(v) => v.as_i64().context("expected integer"),
            _ => bail!("expected integer"),
        }
    }
    fn string(&self, id: Id) -> Result<&str> {
        match self.get(id) {
            Node::Scalar(Value::String(s)) | Node::Global(s) => Ok(s),
            _ => bail!("expected string"),
        }
    }
    fn dims(&self, id: Id) -> Result<Vec<i64>> {
        let dims = self.seq(id)?;
        ensure!(dims.len() <= 16, "invalid tensor rank");
        dims.iter().map(|&i| self.int(i)).collect()
    }
    fn json(&self, id: Id, depth: usize, budget: &mut usize) -> Result<Value> {
        ensure!(depth < 64 && *budget > 0, "excessive checkpoint metadata");
        *budget -= 1;
        Ok(match self.get(id) {
            Node::Scalar(v) => {
                if let Some(s) = v.as_str() {
                    *budget = budget.checked_sub(s.len()).context("metadata too large")?;
                }
                v.clone()
            }
            Node::Seq(s) => Value::Array(
                s.iter()
                    .map(|&i| self.json(i, depth + 1, budget))
                    .collect::<Result<_>>()?,
            ),
            Node::Dict(m) => Value::Object(
                m.iter()
                    .map(|(k, &i)| Ok((k.clone(), self.json(i, depth + 1, budget)?)))
                    .collect::<Result<_>>()?,
            ),
            _ => Value::Null,
        })
    }
}

fn pop(stack: &mut Vec<Id>) -> Result<Id> {
    stack.pop().context("missing pickle operand")
}

fn marked(stack: &mut Vec<Id>, marks: &mut Vec<usize>) -> Result<Vec<Id>> {
    let start = marks.pop().context("missing pickle mark")?;
    ensure!(start <= stack.len(), "invalid pickle mark");
    Ok(stack.split_off(start))
}

fn utf8(data: &mut &[u8], len: usize) -> Result<String> {
    let bytes = data.get(..len).context("truncated string")?;
    *data = &data[len..];
    Ok(String::from_utf8(bytes.to_vec())?)
}

fn decode_pickle(mut data: &[u8]) -> Result<Tree> {
    let mut tree = Tree {
        nodes: Vec::new(),
        root: 0,
    };
    let mut stack = Vec::new();
    let mut memo = HashMap::<u32, Id>::new();
    let mut marks = Vec::new();
    let mut key_budget = 16_777_216usize;

    loop {
        ensure!(
            tree.nodes.len() < 1_000_000 && stack.len() < 500_000 && marks.len() < 512,
            "excessive pickle complexity"
        );
        let op = data.read_u8()?;
        let node = match op {
            b'.' => {
                tree.root = pop(&mut stack)?;
                return Ok(tree);
            }
            0x80 => {
                ensure!(data.read_u8()? <= 5, "unsupported pickle version");
                continue;
            }
            0x95 => {
                data.read_u64::<Le>()?;
                continue;
            }
            b'(' => {
                marks.push(stack.len());
                continue;
            }
            b'X' | 0x8c | 0x8d | b'U' | b'T' => {
                let len = match op {
                    0x8c | b'U' => data.read_u8()? as usize,
                    0x8d => usize::try_from(data.read_u64::<Le>()?)?,
                    _ => data.read_u32::<Le>()? as usize,
                };
                Node::Scalar(Value::String(utf8(&mut data, len)?))
            }
            b'c' => {
                let mut module = String::new();
                let mut name = String::new();
                data.read_line(&mut module)?;
                data.read_line(&mut name)?;
                Node::Global(format!("{} {}", module.trim(), name.trim()))
            }
            0x93 => {
                let name = tree.string(pop(&mut stack)?)?;
                let module = tree.string(pop(&mut stack)?)?;
                ensure!(name.len() + module.len() <= 256, "invalid global");
                Node::Global(format!("{module} {name}"))
            }
            b'J' => Node::Scalar(json!(data.read_i32::<Le>()?)),
            b'K' => Node::Scalar(json!(data.read_u8()?)),
            b'M' => Node::Scalar(json!(data.read_u16::<Le>()?)),
            0x8a | 0x8b => {
                let n = if op == 0x8a {
                    data.read_u8()? as usize
                } else {
                    data.read_u32::<Le>()? as usize
                };
                ensure!(n <= 8, "integer too large");
                let mut bytes = [0u8; 8];
                data.read_exact(&mut bytes[..n])?;
                if n > 0 && bytes[n - 1] >= 128 {
                    bytes[n..].fill(255);
                }
                Node::Scalar(json!(i64::from_le_bytes(bytes)))
            }
            b'G' => Node::Scalar(json!(data.read_f64::<BigEndian>()?)),
            b'N' => Node::Scalar(Value::Null),
            0x88 | 0x89 => Node::Scalar(json!(op == 0x88)),
            b']' | b')' => Node::Seq(vec![]),
            b'}' => Node::Dict(BTreeMap::new()),
            b't' | b'l' => Node::Seq(marked(&mut stack, &mut marks)?),
            0x85..=0x87 => {
                let n = usize::from(op - 0x84);
                ensure!(stack.len() >= n, "short tuple");
                Node::Seq(stack.split_off(stack.len() - n))
            }
            b'q' | b'r' | 0x94 => {
                let idx = match op {
                    b'q' => data.read_u8()? as u32,
                    b'r' => data.read_u32::<Le>()?,
                    _ => memo.len() as u32,
                };
                memo.insert(idx, *stack.last().context("memo without operand")?);
                continue;
            }
            b'h' | b'j' => {
                let idx = if op == b'h' {
                    data.read_u8()? as u32
                } else {
                    data.read_u32::<Le>()?
                };
                stack.push(*memo.get(&idx).context("invalid pickle memo")?);
                continue;
            }
            b'u' | b's' | b'a' | b'e' => {
                let args = match op {
                    b's' => {
                        let value = pop(&mut stack)?;
                        vec![pop(&mut stack)?, value]
                    }
                    b'a' => vec![pop(&mut stack)?],
                    _ => marked(&mut stack, &mut marks)?,
                };
                let dest = *stack.last().context("missing collection")?;
                if op == b's' || op == b'u' {
                    ensure!(args.len() % 2 == 0, "odd dictionary size");
                    for pair in args.as_chunks::<2>().0 {
                        let key = match tree.get(pair[0]) {
                            Node::Scalar(Value::String(s)) => {
                                key_budget =
                                    key_budget.checked_sub(s.len()).context("oversized keys")?;
                                s.clone()
                            }
                            Node::Scalar(Value::Number(n)) => n.to_string(),
                            _ => bail!("unsupported dictionary key"),
                        };
                        let Node::Dict(m) = &mut tree.nodes[dest] else {
                            bail!("expected dictionary")
                        };
                        m.insert(key, pair[1]);
                    }
                } else {
                    let Node::Seq(s) = &mut tree.nodes[dest] else {
                        bail!("expected sequence")
                    };
                    s.extend(args);
                }
                continue;
            }
            b'Q' => Node::Storage(pop(&mut stack)?),
            b'R' => {
                let args = pop(&mut stack)?;
                let func = pop(&mut stack)?;
                let Node::Global(name) = tree.get(func) else {
                    bail!("expected pickle global")
                };
                match name.as_str() {
                    "collections OrderedDict" | "builtins dict" => Node::Dict(BTreeMap::new()),
                    "torch._utils _rebuild_tensor_v2" | "torch._utils _rebuild_tensor" => {
                        Node::Tensor(args)
                    }
                    "torch._utils _rebuild_parameter"
                    | "torch._utils _rebuild_parameter_with_state" => {
                        stack.push(*tree.seq(args)?.first().context("empty parameter")?);
                        continue;
                    }
                    _ => bail!("unsupported checkpoint global {name:.150}"),
                }
            }
            b'b' | b'0' => {
                pop(&mut stack)?;
                continue;
            }
            _ => bail!("unsupported checkpoint opcode 0x{op:02x}"),
        };
        stack.push(tree.nodes.len());
        tree.nodes.push(node);
    }
}

fn read_member(zip: &mut ZipArchive<File>, key: &str, limit: usize) -> Result<Vec<u8>> {
    let member = zip
        .by_name(key)
        .with_context(|| format!("missing storage {key}"))?;
    let size = usize::try_from(member.size())?;
    ensure!(size <= limit, "oversized checkpoint member {key}");
    let mut bytes = Vec::with_capacity(size);
    member.take(size as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() == size, "invalid checkpoint storage size");
    Ok(bytes)
}

struct Reader {
    zip: ZipArchive<File>,
    prefix: String,
    tree: Tree,
    remaining: usize,
}

impl Reader {
    fn open(path: &Path) -> Result<Self> {
        let mut zip =
            ZipArchive::new(File::open(path)?).context("expected a torch.save ZIP checkpoint")?;
        let prefix = zip
            .file_names()
            .find_map(|s| s.strip_suffix("/data.pkl"))
            .context("missing data.pkl")?
            .to_owned();
        if let Ok(mut entry) = zip.by_name(&format!("{prefix}/byteorder")) {
            let mut s = String::new();
            entry.by_ref().take(16).read_to_string(&mut s)?;
            ensure!(
                s.trim() == "little",
                "only little-endian checkpoints are supported"
            );
        }
        let bytes = read_member(&mut zip, &format!("{prefix}/data.pkl"), 16 * 1024 * 1024)?;
        let tree = decode_pickle(&bytes)?;
        tree.dict(tree.root)?;
        Ok(Self {
            zip,
            prefix,
            tree,
            remaining: MAX_CHECKPOINT,
        })
    }

    fn tensor(&mut self, id: Id, device: Device) -> Result<Tensor> {
        let t = &self.tree;
        let Node::Tensor(args) = t.get(id) else {
            bail!("expected weight tensor")
        };
        let [storage, offset, shape, strides, ..] = t.seq(*args)? else {
            bail!("invalid tensor args")
        };
        let Node::Storage(slot) = t.get(*storage) else {
            bail!("invalid persistent tensor reference")
        };
        let [tag, ty, key, _, numel, ..] = t.seq(*slot)? else {
            bail!("invalid storage args")
        };
        ensure!(t.string(*tag)? == "storage", "expected storage tag");
        let storage_type = t
            .string(*ty)?
            .strip_prefix("torch ")
            .context("invalid tensor storage")?;
        let kind = TYPES
            .iter()
            .find(|(_, n)| *n == storage_type)
            .context("unsupported tensor storage")?
            .0;
        let n = usize::try_from(t.int(*numel)?)?;
        let size = n
            .checked_mul(kind.elt_size_in_bytes())
            .context("storage overflow")?;
        ensure!(size <= MAX_STORAGE, "oversized storage");
        self.remaining = self
            .remaining
            .checked_sub(size)
            .context("checkpoint too large")?;
        let dims = t.dims(*shape)?;
        let strides = t.dims(*strides)?;
        let offset = t.int(*offset)?;
        ensure!(
            offset >= 0 && dims.len() == strides.len() && strides.iter().all(|&s| s >= 0),
            "invalid tensor strides"
        );
        let storage_key = t.string(*key)?;
        ensure!(
            storage_key.len() <= 128 && !storage_key.contains('/'),
            "bad storage key"
        );
        let bytes = read_member(
            &mut self.zip,
            &format!("{}/data/{storage_key}", self.prefix),
            size,
        )?;
        ensure!(bytes.len() == size, "wrong storage length");
        let flat = Tensor::f_from_data_size(&bytes, &[n as i64], kind)?;
        Ok(flat
            .f_as_strided(dims.as_slice(), strides.as_slice(), offset)?
            .f_contiguous()?
            .f_to_device(device)?)
    }

    fn metadata(&self) -> Result<Value> {
        let mut meta = json!({});
        let mut budget = 4_194_304;
        for (k, &id) in self.tree.dict(self.tree.root)? {
            if !matches!(k.as_str(), "model" | "weight" | "state_dict" | "optimizer")
                && !matches!(self.tree.get(id), Node::Tensor(_))
            {
                meta[k] = self.tree.json(id, 0, &mut budget)?;
            }
        }
        Ok(meta)
    }

    fn read(mut self, device: Device) -> Result<Checkpoint> {
        let meta = self.metadata()?;
        let root = self.tree.dict(self.tree.root)?;
        let slot = ["weight", "model", "state_dict"]
            .iter()
            .find_map(|k| {
                root.get(*k)
                    .copied()
                    .filter(|&id| matches!(self.tree.get(id), Node::Dict(_)))
            })
            .unwrap_or(self.tree.root);
        let mut weights = Weights::new();
        for (raw_name, tid) in self.tree.dict(slot)?.clone() {
            if !matches!(self.tree.get(tid), Node::Tensor(_)) {
                continue;
            }
            let name = raw_name
                .strip_prefix("module.")
                .or_else(|| raw_name.strip_prefix("_orig_mod."))
                .unwrap_or(&raw_name)
                .to_owned();
            let tensor = self
                .tensor(tid, device)
                .with_context(|| format!("reading tensor {name}"))?;
            weights.insert(name, tensor);
        }
        ensure!(!weights.is_empty(), "no weights found in checkpoint");
        Ok(Checkpoint { meta, weights })
    }
}

/// Inspect checkpoint metadata without loading weight tensors.
pub fn read_metadata(path: impl AsRef<Path>) -> Result<Value> {
    let path = path.as_ref();
    Reader::open(path)
        .and_then(|r| r.metadata())
        .with_context(|| format!("inspecting {}", path.display()))
}

/// Check if a `.pth` checkpoint declares an HSVC architecture.
pub fn is_hsvc_checkpoint(path: impl AsRef<Path>) -> bool {
    read_metadata(path)
        .ok()
        .and_then(|m| {
            m.get("architecture")
                .and_then(Value::as_str)
                .map(|s| matches!(s, "hsvc" | "harmonix"))
        })
        .unwrap_or(false)
}

/// Load a PyTorch `.pth` checkpoint's metadata and tensors onto `device`.
pub fn load(path: impl AsRef<Path>, device: Device) -> Result<Checkpoint> {
    let path = path.as_ref();
    Reader::open(path)
        .and_then(|r| r.read(device))
        .with_context(|| format!("loading {}", path.display()))
}
