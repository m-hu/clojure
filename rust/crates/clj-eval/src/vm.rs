// Copyright (c) Hao Hu. All rights reserved.
// The use and distribution terms for this software are covered by the
// Eclipse Public License 1.0 (http://opensource.org/licenses/eclipse-1.0.php)
// which can be found in the file epl-v10.html at the root of this distribution.
// By using this software in any fashion, you are agreeing to be bound by
// the terms of this license.

//! The register VM (#226): analyzed [`Expr`] trees compile to nested
//! closures ([`Exec`]) over flat per-call register frames.
//!
//! The tree evaluator keeps every local in a linked chain of shared
//! frames (one allocation per `let`/call, a chain walk per read) so
//! closures can capture the chain. Here each fn arity runs over one
//! flat register array sized at compile time: params, `let` and
//! `loop` locals are register writes, `recur` rewrites the loop's
//! registers in place, and closures capture the values they use
//! (Clojure locals are immutable, so a value snapshot is the same
//! observable state the shared frame gave). An analyzed local is an
//! absolute lexical index; the compiler maps each to a register, a
//! captured slot ([`Loc::Up`]), or a `letfn` sibling ([`Loc::Rec`]).
//!
//! Forms the VM does not compile run on the tree evaluator
//! ([`escape`]): the visible locals are copied into a fresh [`Env`]
//! at their lexical indexes, so the tree evaluator sees exactly the
//! frame it would have built. A `recur` from such a subtree arrives
//! as the ordinary `Signal::Recur(values)`; the VM's own `recur`
//! writes the target registers first and signals with an empty
//! vector (no allocation).

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use clj_value::{Map, Set, Symbol, ThrowClass, Throwable, Value, Var, Vector};
use smallvec::SmallVec;

use crate::env::{Env, SharedRegistry};
use crate::error::{NativeError, Signal};
use crate::eval::Evaluator;
use crate::expr::{
    Arity, CaseTest, Catch, DirectCall, Expr, FunExpr, InlineCall, Pattern, VecPattern,
    pattern_count,
};
use crate::ext::{Closure, FastArith};
use clj_reader::Span;

/// Compiled code producing a `T` against the running frame.
pub(crate) type Code<T> =
    Box<dyn for<'f> Fn(&mut Evaluator, &mut Frame<'f>) -> Result<T, Signal> + Send + Sync>;

/// One compiled node: evaluate against the running frame.
pub(crate) type Exec = Code<Value>;

/// A compiled branch test: a form's truthiness (comparisons and
/// boolean intrinsics answer without a boolean `Value`).
pub(crate) type Test = Code<bool>;

/// A running frame: this call's registers, the closure's captured
/// values, and its `letfn` group (empty when none).
pub(crate) struct Frame<'f> {
    pub(crate) regs: &'f mut [Value],
    pub(crate) up: &'f [Value],
    pub(crate) rec: &'f [Value],
}

impl Frame<'_> {
    pub(crate) fn get(&self, loc: Loc) -> &Value {
        match loc {
            Loc::Reg(r) => &self.regs[r],
            Loc::Up(u) => &self.up[u],
            Loc::Rec(j) => &self.rec[j],
        }
    }
}

/// Where a lexical local lives at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loc {
    Reg(usize),
    Up(usize),
    Rec(usize),
}

/// A compiled fn: the closure's code plus the analyzed source (the
/// `Closure::arities` every closure over it shares).
pub(crate) struct CompiledFun {
    pub(crate) display: Arc<str>,
    pub(crate) source: Arc<[Arity]>,
    /// The lexical index of the first param (locals below it are
    /// captured or the fn's own `letfn` names).
    pub(crate) base: usize,
    arities: Box<[CompiledArity]>,
    scalar_scope: Option<Box<ScalarScope>>,
}

impl std::fmt::Debug for CompiledFun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledFun")
            .field("display", &self.display)
            .finish_non_exhaustive()
    }
}

/// An arity's binding preamble as one exec (destructuring steps
/// run before the body).
fn arity_bind(binds: Vec<Exec>) -> Option<Exec> {
    match binds.len() {
        0 => None,
        _ => Some(Box::new(move |ev, f| {
            for b in &binds {
                b(ev, f)?;
            }
            Ok(Value::Nil)
        })),
    }
}

/// One compiled arity: params arrive in registers `0..fixed` (the
/// rest seq at `fixed` when variadic); `bind` destructures them into
/// their names' registers before every body run (initial and after
/// each `recur`).
pub(crate) struct CompiledArity {
    fixed: usize,
    variadic: bool,
    nregs: usize,
    bind: Option<Exec>,
    body: Exec,
    scalar: Option<Box<ScalarArity>>,
}

/// Capture indexes shared by the function's scalar arities.
struct ScalarScope {
    rec: Box<[usize]>,
    captures: Box<[usize]>,
}

/// A fixed arity compiles to scalar code once it runs enough calls
/// or is used as a reducer over a counted range.
struct ScalarArity {
    arity: usize,
    calls: AtomicU32,
    program: OnceLock<Option<Box<crate::vm_scalar::ScalarFunction>>>,
}

/// A VM closure's run-time half: the code, the captured values, and
/// the `letfn` group (set once every sibling exists).
#[derive(Clone)]
pub(crate) struct VmCode {
    pub(crate) fun: Arc<CompiledFun>,
    pub(crate) captured: Arc<[Value]>,
    pub(crate) rec: Option<Arc<OnceLock<Box<[Value]>>>>,
}

impl std::fmt::Debug for VmCode {
    /// The group is cyclic (a named fn is its own sibling), so only
    /// its size shows.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmCode")
            .field("fun", &self.fun)
            .field("captured", &self.captured)
            .field(
                "rec",
                &self.rec.as_ref().and_then(|g| g.get()).map(|g| g.len()),
            )
            .finish()
    }
}

impl VmCode {
    fn recursive_bindings(&self) -> &[Value] {
        self.rec
            .as_ref()
            .and_then(|g| g.get())
            .map_or(&[][..], |g| &g[..])
    }
}

/// A compiled top-level form and its register count.
pub(crate) struct TopCode {
    nregs: usize,
    exec: Exec,
}

/// One inlined HOF parameter (see
/// [`Compiler::bind_inline_param`]): the register taking the raw
/// value each iteration plus, for a destructured pattern, the
/// step unpacking it into the pattern's registers.
struct InlineParam {
    raw: usize,
    bind: Option<Exec>,
}

/// One fused `for` level's coll: an indexed vector or a counted
/// long range (`None`: walk as a seq).
enum ForInput {
    Vec(Vector, usize),
    Range(i64, i64, usize),
}

/// A fused `for` level's coll when directly indexable.
fn for_input(coll: &Value) -> Option<ForInput> {
    if let Value::Vector(v) = coll {
        return Some(ForInput::Vec(v.clone(), v.len()));
    }
    let (cur, step, n) = crate::seqs::long_range(coll)?;
    Some(ForInput::Range(
        cur,
        step,
        usize::try_from(n).unwrap_or(usize::MAX),
    ))
}

impl ForInput {
    /// The level's item count.
    fn len(&self) -> usize {
        match self {
            ForInput::Vec(_, len) => *len,
            ForInput::Range(_, _, n) => *n,
        }
    }

    /// The level's `k`th item in order (like `walk_direct`'s).
    fn at(&self, k: usize) -> Value {
        match self {
            ForInput::Vec(v, _) => v.get(k).unwrap_or(Value::Nil),
            ForInput::Range(cur, step, _) => Value::Int(cur + (k as i64) * step),
        }
    }
}

/// A matched two-level `for` comprehension (see `for_nest_shape`):
/// an outer `mapcat` stage over an inner `map`/`__for-keep*`
/// stage, with the pieces the fused walk compiles. Anything else
/// (other arities, named/rest/multi-arity fns, deeper nests,
/// `:while`, a computed skip) falls back.
struct ForNest<'e> {
    mapcat: &'e DirectCall,
    inner: &'e DirectCall,
    outer_pat: &'e Pattern,
    inner_pat: &'e Pattern,
    inner_coll: &'e Expr,
    inner_body: &'e [Expr],
    skip: Option<&'e Expr>,
}

/// Snapshot a for-nest's three call sites (a rebound op falls
/// back).
fn nest_sites(calls: [&DirectCall; 3]) -> [crate::vm_ops::Site; 3] {
    calls.map(|c| crate::vm_ops::Site::new(site_of(c)))
}

/// A for-nest's liveness body: the inner body plus trailing
/// synthetic uses keeping the outer params live (they rebind
/// per outer item, not per inner one, so the inner body must
/// never move them).
fn nest_live_body(inner_body: &[Expr], outer_pat: &Pattern, base: usize) -> Vec<Expr> {
    let mut live_body = inner_body.to_vec();
    live_body.extend((0..pattern_count(outer_pat)).map(|k| Expr::Local(base + k)));
    live_body
}

/// One `try_for_count` item: bind it, run the body, and answer
/// whether it counts (not dropped by the skip identity).
fn for_count_item(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    head: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
) -> Result<bool, Signal> {
    set_reg(&mut f.regs[raw], head);
    if let Some(bind) = bind {
        bind(ev, f)?;
    }
    let mut out = Value::Nil;
    for step in body.iter() {
        out = step(ev, f)?;
    }
    let dropped = match skip_val {
        Some(skip) => crate::lazy::keep_dropped(&out, Some(skip)),
        None => false,
    };
    Ok(!dropped)
}

/// A `try_for_count` direct inner walk: index and count.
#[allow(clippy::too_many_arguments)]
fn for_count_direct(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    inner_walk: &ForInput,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
    n: &mut usize,
) -> Result<(), Signal> {
    for k in 0..inner_walk.len() {
        let head = inner_walk.at(k);
        if for_count_item(ev, f, head, raw, bind, body, skip_val)? {
            *n += 1;
        }
    }
    Ok(())
}

/// A `try_for_count` seq inner walk: step and count.
#[allow(clippy::too_many_arguments)]
fn for_count_seq(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    inner_coll: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
    n: &mut usize,
) -> Result<(), Signal> {
    use crate::ns::signal_to_native;
    use crate::seqs::{Walk, walk_seq};
    walk_seq(ev, inner_coll, |ev, head| {
        if for_count_item(ev, f, head.clone(), raw, bind, body, skip_val)
            .map_err(signal_to_native)?
        {
            *n += 1;
        }
        Ok(Walk::Continue)
    })
    .map_err(|e| ev.throw(e))?;
    Ok(())
}

/// A `try_for_count` walk: the outer level direct, each inner
/// coll direct or stepped.
#[allow(clippy::too_many_arguments)]
fn for_count_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    outer_walk: &ForInput,
    outer_raw: usize,
    outer_bind: &Option<Exec>,
    inner_coll_op: &Operand,
    inner_raw: usize,
    inner_bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        let mut n: usize = 0;
        for oi in 0..outer_walk.len() {
            let outer_head = outer_walk.at(oi);
            set_reg(&mut f.regs[outer_raw], outer_head);
            if let Some(bind) = outer_bind {
                bind(ev, f)?;
            }
            let inner_coll = inner_coll_op.eval(ev, f)?;
            match for_input(&inner_coll) {
                Some(inner_walk) => {
                    for_count_direct(
                        ev,
                        f,
                        &inner_walk,
                        inner_raw,
                        inner_bind,
                        body,
                        skip_val,
                        &mut n,
                    )?;
                }
                None => {
                    for_count_seq(
                        ev, f, inner_coll, inner_raw, inner_bind, body, skip_val, &mut n,
                    )?;
                }
            }
        }
        Ok(Value::Int(n as i64))
    })
}

/// Evaluate an optional operand.
fn eval_opt_operand(
    op: &Option<Operand>,
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
) -> Result<Option<Value>, Signal> {
    match op {
        Some(op) => Ok(Some(op.eval(ev, f)?)),
        None => Ok(None),
    }
}

/// A foldable for-reduce (see `try_for_reduce`): `(reduce f
/// [init] for-form)` over a two-level nest. Returns `f`, the
/// init, the form, and the nest.
fn for_reduce_shape<'e>(
    call: &'e DirectCall,
) -> Option<(&'e Expr, Option<&'e Expr>, &'e Expr, ForNest<'e>)> {
    let (args, Some("reduce")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
        return None;
    };
    let (f, init, for_form) = match args {
        [f, init, for_form] => (f, Some(init), for_form),
        [f, for_form] => (f, None, for_form),
        _ => return None,
    };
    let nest = for_nest_shape(for_form)?;
    Some((f, init, for_form, nest))
}

/// One `try_for_reduce` native fallback: the ordinary reduce on
/// the evaluated values.
fn for_reduce_native(
    ev: &mut Evaluator,
    span: Span,
    f_val: Value,
    acc_val: Option<Value>,
    for_val: Value,
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        let mut args: SmallVec<[Value; 4]> = SmallVec::new();
        args.push(f_val);
        if let Some(init) = acc_val {
            args.push(init);
        }
        args.push(for_val);
        crate::seqs::native_reduce_owned(ev, args).map_err(|e| ev.throw(e))
    })
}

/// One `try_for_reduce` fold step: combine `out` into the
/// accumulator (a `reduced` output stops the walk with its
/// value, like the native).
fn for_reduce_fold(
    ev: &mut Evaluator,
    out: Value,
    acc: &mut Option<Value>,
    prep: &Option<Prepared<'_>>,
    f_val: &Value,
) -> Result<bool, Signal> {
    match acc.take() {
        Some(taken) => {
            let stepped = match prep {
                Some(p) => p.call2(ev, taken, out)?,
                None => {
                    let mut step_args: SmallVec<[Value; 4]> = SmallVec::new();
                    step_args.push(taken);
                    step_args.push(out);
                    crate::seqs::call_checked_owned(ev, f_val, step_args)
                        .map_err(|e| ev.throw(e))?
                }
            };
            if let Some(inner) = crate::core::as_reduced(&stepped) {
                *acc = Some(inner.clone());
                return Ok(true);
            }
            *acc = Some(stepped);
        }
        None => *acc = Some(out),
    }
    Ok(false)
}

/// One `try_for_reduce` item: bind it, run the body, and
/// answer the output unless the skip identity drops it.
fn for_reduce_item(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    head: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
) -> Result<Option<Value>, Signal> {
    set_reg(&mut f.regs[raw], head);
    if let Some(bind) = bind {
        bind(ev, f)?;
    }
    let mut out = Value::Nil;
    for step in body.iter() {
        out = step(ev, f)?;
    }
    if let Some(skip) = skip_val {
        if crate::lazy::keep_dropped(&out, Some(skip)) {
            return Ok(None);
        }
    }
    Ok(Some(out))
}

/// A `try_for_reduce` direct inner walk: fold indexed items
/// (answers whether a `reduced` stopped the walk).
#[allow(clippy::too_many_arguments)]
fn for_reduce_direct(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    inner_walk: &ForInput,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
    acc: &mut Option<Value>,
    prep: &Option<Prepared<'_>>,
    f_val: &Value,
) -> Result<bool, Signal> {
    for k in 0..inner_walk.len() {
        let head = inner_walk.at(k);
        let Some(out) = for_reduce_item(ev, f, head, raw, bind, body, skip_val)? else {
            continue;
        };
        if for_reduce_fold(ev, out, acc, prep, f_val)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A `try_for_reduce` seq inner walk: fold stepped items
/// (answers whether a `reduced` stopped the walk).
#[allow(clippy::too_many_arguments)]
fn for_reduce_seq(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    inner_coll: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
    acc: &mut Option<Value>,
    prep: &Option<Prepared<'_>>,
    f_val: &Value,
) -> Result<bool, Signal> {
    use crate::ns::signal_to_native;
    use crate::seqs::{Walk, walk_seq};
    let mut stopped = false;
    walk_seq(ev, inner_coll, |ev, head| {
        let Some(out) = for_reduce_item(ev, f, head.clone(), raw, bind, body, skip_val)
            .map_err(signal_to_native)?
        else {
            return Ok(Walk::Continue);
        };
        if for_reduce_fold(ev, out, acc, prep, f_val).map_err(signal_to_native)? {
            stopped = true;
            return Ok(Walk::Stop);
        }
        Ok(Walk::Continue)
    })
    .map_err(|e| ev.throw(e))?;
    Ok(stopped)
}

/// A `try_for_reduce` walk: the outer level direct, each inner
/// coll direct or stepped, folding through `f` (the two-arg
/// form seeds from the first item, like the native).
#[allow(clippy::too_many_arguments)]
fn for_reduce_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    outer_walk: &ForInput,
    outer_raw: usize,
    outer_bind: &Option<Exec>,
    inner_coll_op: &Operand,
    inner_raw: usize,
    inner_bind: &Option<Exec>,
    body: &[Exec],
    skip_val: &Option<Value>,
    acc_val: Option<Value>,
    prep: &Option<Prepared<'_>>,
    f_val: &Value,
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        let mut acc = acc_val;
        'outer: for oi in 0..outer_walk.len() {
            let outer_head = outer_walk.at(oi);
            set_reg(&mut f.regs[outer_raw], outer_head);
            if let Some(bind) = outer_bind {
                bind(ev, f)?;
            }
            let inner_coll = inner_coll_op.eval(ev, f)?;
            match for_input(&inner_coll) {
                Some(inner_walk) => {
                    if for_reduce_direct(
                        ev,
                        f,
                        &inner_walk,
                        inner_raw,
                        inner_bind,
                        body,
                        skip_val,
                        &mut acc,
                        prep,
                        f_val,
                    )? {
                        break 'outer;
                    }
                }
                None => {
                    if for_reduce_seq(
                        ev, f, inner_coll, inner_raw, inner_bind, body, skip_val, &mut acc, prep,
                        f_val,
                    )? {
                        break 'outer;
                    }
                }
            }
        }
        match acc {
            Some(v) => Ok(v),
            None => crate::seqs::call_checked(ev, f_val, &[]).map_err(|e| ev.throw(e)),
        }
    })
}

/// A one-param anonymous fn literal's arity: single arity, no
/// rest (see [`Compiler::try_mapv_inline`]'s shape rules).
fn fn_arity_shape(f: &Expr) -> Option<&Arity> {
    anon_fn_arity(f).map(|(_, arity)| arity)
}

/// The one body form of a one-param anonymous fn literal
/// `(fn [x] body)`.
fn fn1_body(f: &Expr) -> Option<&Expr> {
    let arity = fn_arity_shape(f)?;
    let ([Pattern::Symbol(_)], [body]) = (arity.fixed.as_slice(), arity.body.as_slice()) else {
        return None;
    };
    Some(body)
}

/// An anonymous fn literal with one fixed arity (no rest): the fn
/// and that arity.
fn anon_fn_arity(f: &Expr) -> Option<(&FunExpr, &Arity)> {
    let Expr::Fn(fun) = f else {
        return None;
    };
    // Anonymous only: named fns analyze to `LetFn`, so the display
    // arm never fires alone — it rides the rest check's line.
    let anon = fun.display.contains("/fn--");
    let [arity] = &fun.arities[..] else {
        return None;
    };
    if !anon || arity.rest.is_some() {
        return None;
    }
    Some((fun, arity))
}

/// A one-arg anonymous fn's vector element pattern: the fn body
/// plus the fixed symbol count (`None` for any other shape).
fn anon_vec_body(pred: &Expr) -> Option<(&[Expr], usize)> {
    let arity = fn_arity_shape(pred)?;
    let [elem_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let Pattern::Vec(vp) = elem_pat else {
        return None;
    };
    if vp.rest.is_some() || vp.as_sym.is_some() {
        return None;
    }
    if !vp.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    Some((&arity.body, vp.fixed.len()))
}

/// Match `(mapcat (fn [i] INNER) r1)` with `INNER` a single map
/// or keep stage over a literal fn, as `for` expands two
/// bindings (see `for_nest_shape`).
fn for_nest_shape(for_form: &Expr) -> Option<ForNest<'_>> {
    let Expr::DirectNative(mapcat) = for_form else {
        return None;
    };
    if crate::vm_ops::core_name(mapcat) != Some("mapcat") {
        return None;
    }
    let [outer_fn, _] = mapcat.args.as_slice() else {
        return None;
    };
    let outer_arity = fn_arity_shape(outer_fn)?;
    let [outer_pat] = outer_arity.fixed.as_slice() else {
        return None;
    };
    let [inner_form] = outer_arity.body.as_slice() else {
        return None;
    };
    let Expr::DirectNative(inner) = inner_form else {
        return None;
    };
    match crate::vm_ops::core_name(inner) {
        Some("map") => {
            let [inner_fn, inner_coll] = inner.args.as_slice() else {
                return None;
            };
            let inner_arity = fn_arity_shape(inner_fn)?;
            let (inlineable, _) = mapv_inlineable_strict(&inner_arity.body);
            if !inlineable {
                return None;
            }
            let [inner_pat] = inner_arity.fixed.as_slice() else {
                return None;
            };
            Some(ForNest {
                mapcat,
                inner,
                outer_pat,
                inner_pat,
                inner_coll,
                inner_body: &inner_arity.body,
                skip: None,
            })
        }
        Some("__for-keep*") => {
            let [inner_fn, inner_coll, skip] = inner.args.as_slice() else {
                return None;
            };
            if !matches!(skip, Expr::Global(_) | Expr::Quote(_) | Expr::Literal(_)) {
                return None;
            }
            let inner_arity = fn_arity_shape(inner_fn)?;
            let (inlineable, _) = mapv_inlineable_strict(&inner_arity.body);
            if !inlineable {
                return None;
            }
            let [inner_pat] = inner_arity.fixed.as_slice() else {
                return None;
            };
            Some(ForNest {
                mapcat,
                inner,
                outer_pat,
                inner_pat,
                inner_coll,
                inner_body: &inner_arity.body,
                skip: Some(skip),
            })
        }
        _ => None,
    }
}

/// A shared nil for borrowed map-kv lookups.
const MAP_KV_NIL: Value = Value::Nil;

/// One `try_mapv_map_str` part: the key, the value, a `(:kw
/// v)` lookup, or a hoisted read.
pub(crate) enum MapvStrPart {
    Key,
    Val,
    Kw(Value),
    Hoist(usize),
}

/// A mappable map-str (see `try_mapv_map_str`): `(mapv (fn
/// [[k v]] (str ...)) coll)`. Returns the collection and the
/// `str` call.
pub(crate) fn mapv_map_str_shape(call: &DirectCall) -> Option<(&Expr, &DirectCall)> {
    let ([pred, coll], Some("mapv")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
    else {
        return None;
    };
    let Expr::Fn(fun) = pred else {
        return None;
    };
    // Anonymous only: named fns analyze to `LetFn`, so the display
    // arm never fires alone — it rides the rest check's line.
    let anon = fun.display.contains("/fn--");
    let [arity] = &fun.arities[..] else {
        return None;
    };
    if !anon || arity.rest.is_some() {
        return None;
    }
    let [elem_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let Pattern::Vec(vp) = elem_pat else {
        return None;
    };
    pat_vec_syms(vp, 2)?;
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::DirectNative(str_call) = body else {
        return None;
    };
    if crate::vm_ops::core_name(str_call) != Some("str") {
        return None;
    }
    if str_call.args.is_empty() {
        return None;
    }
    Some((coll, str_call))
}

/// `try_mapv_map_str` parts over the pair params: keys, values,
/// keyword lookups, and hoisted reads. Returns the parts, the
/// hoisted operands, and whether any keyword part reads values.
fn mapv_map_str_parts(
    compiler: &mut Compiler,
    args: &[Expr],
    base: usize,
) -> Option<(Vec<MapvStrPart>, Vec<crate::vm_ops::InPlace>, bool)> {
    let mut parts: Vec<MapvStrPart> = Vec::with_capacity(args.len());
    let mut hoists: Vec<crate::vm_ops::InPlace> = Vec::new();
    let mut has_kw = false;
    for p in args {
        if let Expr::Local(i) = p {
            if *i == base {
                parts.push(MapvStrPart::Key);
                continue;
            }
            if *i == base + 1 {
                parts.push(MapvStrPart::Val);
                continue;
            }
        }
        if let Some(kw) = map_kv_target(p, base + 1) {
            has_kw = true;
            parts.push(MapvStrPart::Kw(Value::Keyword(kw)));
            continue;
        }
        parts.push(MapvStrPart::Hoist(hoists.len()));
        hoists.push(compiler.in_place(p)?);
    }
    Some((parts, hoists, has_kw))
}

/// One `try_mapv_map_str` walk: each entry's parts through the
/// same `str` builder. `None` (a keyword read over a value that
/// is neither a map nor nil) declines before any part prints, so
/// the ordinary call reruns nothing.
fn mapv_map_str_walk(
    ev: &mut Evaluator,
    span: Span,
    m: &Map,
    parts: &[MapvStrPart],
    hoisted: &[Value],
    has_kw: bool,
) -> Result<Option<Value>, Signal> {
    if has_kw && !map_vals_lookupable(m) {
        return Ok(None);
    }
    ev.with_native_span(span, |ev| {
        mapv_map_str_rows(ev, m, parts, hoisted).map_err(|e| ev.throw(e))
    })
    .map(Some)
}

/// Whether every value of `m` answers a keyword lookup without a
/// call (a map or nil): a `try_mapv_map_str` keyword part reads
/// only those.
pub(crate) fn map_vals_lookupable(m: &Map) -> bool {
    m.iter()
        .all(|(_, v)| matches!(v, Value::Map(_) | Value::Nil))
}

/// The `try_mapv_map_str` rows of `m` (see [`mapv_map_str_walk`]):
/// one string per entry, its parts through the `str` builder.
pub(crate) fn mapv_map_str_rows(
    ev: &mut Evaluator,
    m: &Map,
    parts: &[MapvStrPart],
    hoisted: &[Value],
) -> Result<Value, NativeError> {
    let mut out = Vec::with_capacity(m.iter().size_hint().0);
    for (k, v) in m.iter() {
        let mut s = String::new();
        for p in parts {
            let pv: &Value = match p {
                MapvStrPart::Key => k,
                MapvStrPart::Val => v,
                MapvStrPart::Kw(kv) => match v {
                    Value::Map(vm) => vm.get(kv).unwrap_or(&MAP_KV_NIL),
                    _ => &MAP_KV_NIL,
                },
                MapvStrPart::Hoist(i) => &hoisted[*i],
            };
            crate::core::str_push(&mut s, ev, pv)?;
        }
        out.push(Value::Str(s.into()));
    }
    Ok(Value::Vector(Vector::from_vec(out)))
}

/// One `try_some_map_kv` walk outcome: a hit key, a miss, or a
/// decline (the ordinary call).
pub(crate) enum KvOut {
    Hit(Value),
    Miss,
    Decline,
}

/// Walk one `try_some_map_kv` map: the first key whose value
/// equals `x` under the keyword.
pub(crate) fn some_map_kv_walk(m: &Map, kw: &Value, x: &Value) -> KvOut {
    for (k, v) in m.iter() {
        let kv: &Value = match v {
            Value::Map(vm) => vm.get(kw).unwrap_or(&MAP_KV_NIL),
            Value::Nil => &MAP_KV_NIL,
            _ => return KvOut::Decline,
        };
        match map_kv_plain_eq(kv, x) {
            Some(true) => return KvOut::Hit(k.clone()),
            Some(false) => continue,
            None => return KvOut::Decline,
        }
    }
    KvOut::Miss
}

/// A `try_some_map_kv` returned local: the key param, allowing a
/// one-form `do` around it.
fn some_map_kv_ret(then: &Expr, base: usize) -> Option<()> {
    let returned = match then {
        Expr::Local(i) => i,
        Expr::Do(body) => match body.as_slice() {
            [Expr::Local(i)] => i,
            _ => return None,
        },
        _ => return None,
    };
    if *returned != base {
        return None;
    }
    Some(())
}

/// A searchable map-kv (see `try_some_map_kv`): `(some (fn [[k
/// v]] (when (= (:kw v) x) k)) coll)`. Returns the collection,
/// the `=` call, the keyword, and the compared form.
pub(crate) fn some_map_kv_shape(
    call: &DirectCall,
    base: usize,
) -> Option<(&Expr, &DirectCall, clj_value::Keyword, &Expr)> {
    let ([pred, coll], Some("some")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
    else {
        return None;
    };
    let Expr::Fn(fun) = pred else {
        return None;
    };
    // Anonymous only: named fns analyze to `LetFn`, so the display
    // arm never fires alone — it rides the arity check's line.
    let anon = fun.display.contains("/fn--");
    if !anon || fun.arities.len() != 1 {
        return None;
    }
    let arity = &fun.arities[0];
    if arity.rest.is_some() {
        return None;
    }
    let [elem_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let Pattern::Vec(vp) = elem_pat else {
        return None;
    };
    if vp.rest.is_some() || vp.as_sym.is_some() {
        return None;
    }
    if vp.fixed.len() != 2 || !vp.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = body else {
        return None;
    };
    let Expr::Literal(Value::Nil) = els.as_ref() else {
        return None;
    };
    // `when` wraps its body in a `do`.
    some_map_kv_ret(then.as_ref(), base)?;
    let Expr::DirectNative(eq) = test.as_ref() else {
        return None;
    };
    if crate::vm_ops::core_name(eq) != Some("=") {
        return None;
    }
    let [a, b] = eq.args.as_slice() else {
        return None;
    };
    let (kw, x_expr) = map_kv_target(a, base + 1)
        .map(|kw| (kw, b))
        .or_else(|| map_kv_target(b, base + 1).map(|kw| (kw, a)))?;
    Some((coll, eq, kw, x_expr))
}

/// A literal or a local bound before visible count `base`: an
/// operand a fused walk reads once, outside the fn whose params
/// start at `base` (#277: the key or value param itself is unbound
/// there).
pub(crate) fn outer_operand(e: &Expr, base: usize) -> bool {
    matches!(e, Expr::Literal(_)) || matches!(e, Expr::Local(i) if *i < base)
}

/// A `(:kw v)` one-arg keyword lookup of local `v`: the keyword
/// (`None` for any other shape, including a fallback arg).
pub(crate) fn map_kv_target(e: &Expr, v: usize) -> Option<clj_value::Keyword> {
    let Expr::Invoke { head, args, .. } = e else {
        return None;
    };
    let Expr::Literal(Value::Keyword(kw)) = head.as_ref() else {
        return None;
    };
    let [target] = args.as_slice() else {
        return None;
    };
    let Expr::Local(i) = target else {
        return None;
    };
    if *i != v {
        return None;
    }
    Some(kw.clone())
}

/// Same-variant scalar equality (`None`: look the pair up the
/// ordinary way — cross-type numerics and exotic values keep
/// `=`'s semantics, including any user-defined equality).
fn map_kv_plain_eq(a: &Value, b: &Value) -> Option<bool> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some(x == y),
        (Value::Double(x), Value::Double(y)) => Some(x == y),
        (Value::Bool(x), Value::Bool(y)) => Some(x == y),
        (Value::Char(x), Value::Char(y)) => Some(x == y),
        (Value::Str(x), Value::Str(y)) => Some(x == y),
        (Value::Keyword(x), Value::Keyword(y)) => Some(x == y),
        (Value::Symbol(x), Value::Symbol(y)) => Some(x == y),
        (Value::Nil, Value::Nil) => Some(true),
        _ => None,
    }
}

/// A matched probe-table let (see `probe_table_shape`): one
/// binding builds a geometric-progression table the body loop
/// probes a bounded number of times.
pub(crate) struct ProbeTable<'e> {
    pub(crate) table_pos: usize,
    pub(crate) j0: &'e Expr,
    pub(crate) c0: &'e Expr,
    pub(crate) q: &'e Expr,
    pub(crate) g: &'e Expr,
    pub(crate) p: &'e Expr,
    digit: &'e Expr,
    pub(crate) k0: &'e Expr,
    dxinits: [&'e Expr; 3],
    pub(crate) e: &'e Expr,
    digit_test: &'e Expr,
    digit_twt: bool,
    key: &'e Expr,
    linits: Vec<Option<&'e Expr>>,
    dk_pos: usize,
    steps: Vec<&'e Expr>,
    sites: Vec<&'e DirectCall>,
}

/// A table-probe loop's compiled operands (see
/// `try_table_probes`).
struct TableProbeOps {
    full: Exec,
    inits: Vec<Exec>,
    regs: Vec<usize>,
    table_pos: usize,
    e_ip: crate::vm_ops::InPlace,
    q_ip: crate::vm_ops::InPlace,
    g_ip: crate::vm_ops::InPlace,
    p_ip: crate::vm_ops::InPlace,
    c0_ip: crate::vm_ops::InPlace,
    j0_ip: crate::vm_ops::InPlace,
    k0_ip: crate::vm_ops::InPlace,
    digit: Exec,
    dregs: Vec<usize>,
    dxinits: Vec<Exec>,
    test: Exec,
    key: Exec,
    dk_reg: usize,
    lexecs: Vec<(usize, Exec)>,
    lregs: Vec<usize>,
    steps: Vec<Exec>,
    digit_twt: bool,
}

/// A table-probe digit loop (see `try_table_probes`): while the
/// test misses, scan the table for the key and step the digit
/// registers.
#[allow(clippy::too_many_arguments)]
fn table_probe_loop(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    test: &Exec,
    key: &Exec,
    digit_twt: bool,
    j0: i64,
    q: i64,
    c0: i64,
    g: i64,
    p: i64,
    dk_reg: usize,
    lexecs: &[(usize, Exec)],
    lregs: &[usize],
    steps: &[Exec],
    dregs: &[usize],
) -> Result<(), Signal> {
    loop {
        let done = test(ev, f)?;
        if done.is_truthy() == digit_twt {
            break;
        }
        let target = key(ev, f)?;
        let dk = match &target {
            Value::Int(t) => table_probe_scan(j0, q, c0, g, p, *t),
            _ => None,
        };
        set_reg(
            &mut f.regs[dk_reg],
            dk.map(Value::Int).unwrap_or(Value::Nil),
        );
        for (li, exec) in lexecs {
            let v = exec(ev, f)?;
            set_reg(&mut f.regs[lregs[*li]], v);
        }
        let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
        for s in steps {
            vals.push(s(ev, f)?);
        }
        for (r, v) in dregs.iter().zip(vals.iter_mut()) {
            set_reg(&mut f.regs[*r], std::mem::replace(v, Value::Nil));
        }
    }
    Ok(())
}

/// A table-probe seeded fallback: evaluate the table init
/// into its register, then run the digit road.
fn table_probe_seeded(
    ops: &TableProbeOps,
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
) -> Result<Value, Signal> {
    let tv = ops.inits[ops.table_pos](ev, f)?;
    set_reg(&mut f.regs[ops.regs[ops.table_pos]], tv);
    (ops.digit)(ev, f)
}

/// Unpack table-probe hoisted integers: `(e, q, g, p, c0, j0,
/// k0)` (`None` runs the seeded road).
#[allow(clippy::type_complexity)]
fn table_probe_ints(
    ops: &TableProbeOps,
    f: &Frame<'_>,
) -> Option<(i64, i64, i64, i64, i64, i64, i64)> {
    let Value::Int(e) = ops.e_ip.get(f) else {
        return None;
    };
    if *e > 8 {
        return None;
    }
    let (
        Value::Int(q),
        Value::Int(g),
        Value::Int(p),
        Value::Int(c0),
        Value::Int(j0),
        Value::Int(k0),
    ) = (
        ops.q_ip.get(f),
        ops.g_ip.get(f),
        ops.p_ip.get(f),
        ops.c0_ip.get(f),
        ops.j0_ip.get(f),
        ops.k0_ip.get(f),
    )
    else {
        return None;
    };
    let (q, g, p, c0, j0, k0) = (*q, *g, *p, *c0, *j0, *k0);
    table_probe_exact(g, p, c0, k0).then_some((*e, q, g, p, c0, j0, k0))
}

/// Whether a probe-table scan steps exactly (see
/// [`table_probe_scan`]): `p` neither `0` nor `-1`, a non-negative
/// digit start, and products that fit.
pub(crate) fn table_probe_exact(g: i64, p: i64, c0: i64, k0: i64) -> bool {
    p != 0 && p != -1 && k0 >= 0 && table_probe_fits(c0, g) && table_probe_fits(p, g)
}

/// Run one table-probe loop (see `try_table_probes`): seed the
/// bindings, unpack the hoisted integers, and run the digit
/// loop — anything exotic runs the seeded ordinary road.
fn table_probe_run(
    ops: &TableProbeOps,
    sites: &[crate::vm_ops::Site],
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
) -> Result<Value, Signal> {
    if !sites_ok(sites, ev) {
        return (ops.full)(ev, f);
    }
    for (i, init) in ops.inits.iter().enumerate() {
        if i == ops.table_pos {
            continue;
        }
        let v = init(ev, f)?;
        set_reg(&mut f.regs[ops.regs[i]], v);
    }
    set_reg(&mut f.regs[ops.regs[ops.table_pos]], Value::Nil);
    let Some((_, q, g, p, c0, j0, k0)) = table_probe_ints(ops, f) else {
        return table_probe_seeded(ops, ev, f);
    };
    set_reg(&mut f.regs[ops.dregs[0]], Value::Int(k0));
    for (exec, r) in ops.dxinits.iter().zip(ops.dregs.iter().skip(1)) {
        let v = exec(ev, f)?;
        set_reg(&mut f.regs[*r], v);
    }
    table_probe_loop(
        ev,
        f,
        &ops.test,
        &ops.key,
        ops.digit_twt,
        j0,
        q,
        c0,
        g,
        p,
        ops.dk_reg,
        &ops.lexecs,
        &ops.lregs,
        &ops.steps,
        &ops.dregs,
    )?;
    Ok(std::mem::replace(&mut f.regs[ops.dregs[1]], Value::Nil))
}

/// Match `(let [.. t (loop [j j0 cur c0 t2 {}]
/// (if (>= j q) t2 (recur (inc j) (rem (* cur g) p)
/// (assoc t2 cur j)))) ..] digit-loop)` with a digit loop the
/// table feeds through exactly one `(get t key)`: all-symbol
/// bindings, the table unread anywhere else, and single-form
/// bodies throughout.
/// A probe-table let's head: symbol bindings plus a digit
/// loop over four symbol bindings. Returns the digit loop, its
/// bindings, and its body.
#[allow(clippy::type_complexity)]
fn probe_let_head<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
) -> Option<(&'e Expr, &'e [(Pattern, Expr)], &'e [Expr])> {
    if bindings.is_empty()
        || !bindings
            .iter()
            .all(|(p, _)| matches!(p, Pattern::Symbol(_)))
    {
        return None;
    }
    let [digit] = body else {
        return None;
    };
    let Expr::Loop {
        bindings: d_bindings,
        body: d_body,
    } = digit
    else {
        return None;
    };
    if d_bindings.len() != 4
        || !d_bindings
            .iter()
            .all(|(p, _)| matches!(p, Pattern::Symbol(_)))
    {
        return None;
    }
    Some((digit, d_bindings, d_body))
}

/// A probe-table digit test: `(if (>= dk e) ...)`. Returns
/// the test, the call, the bound, and the branches.
fn probe_digit_test(
    d_body: &[Expr],
    d: usize,
) -> Option<(&Expr, &DirectCall, &Expr, &Expr, &Expr)> {
    let [
        Expr::If {
            test: d_test,
            then: d_then,
            els: d_els,
        },
    ] = d_body
    else {
        return None;
    };
    let Expr::DirectNative(d_ge) = d_test.as_ref() else {
        return None;
    };
    if crate::vm_ops::core_name(d_ge) != Some(">=") {
        return None;
    }
    let [Expr::Local(dk), e] = d_ge.args.as_slice() else {
        return None;
    };
    if *dk != d {
        return None;
    }
    Some((d_test.as_ref(), d_ge, e, d_then.as_ref(), d_els.as_ref()))
}

/// Split a probe-table's recur/term branches: the recur runs
/// under one inner let, the other branch answers directly.
/// Returns the let's parts, the term, and whether the test was
/// flipped.
#[allow(clippy::type_complexity)]
fn probe_term_split<'e>(
    d_then: &'e Expr,
    d_els: &'e Expr,
) -> Option<(&'e [(Pattern, Expr)], &'e [Expr], &'e Expr, bool)> {
    match (d_then, d_els) {
        (Expr::Let { bindings, body }, term) => Some((bindings, body, term, false)),
        (term, Expr::Let { bindings, body }) => Some((bindings, body, term, true)),
        _ => None,
    }
}

/// A probe-table recur-let: symbol bindings, a 4-arg recur, and
/// exactly one `(get t key)` probe. Returns the probe
/// position, call, key, and table slot plus the bindings and
/// recur args.
#[allow(clippy::type_complexity)]
fn probe_recur_scan<'e>(
    l_bindings: &'e [(Pattern, Expr)],
    l_body: &'e [Expr],
) -> Option<(
    usize,
    &'e DirectCall,
    &'e Expr,
    usize,
    &'e [(Pattern, Expr)],
    &'e [Expr],
)> {
    if !l_bindings
        .iter()
        .all(|(p, _)| matches!(p, Pattern::Symbol(_)))
    {
        return None;
    }
    let [Expr::Recur(l_recur)] = l_body else {
        return None;
    };
    // Four args: the recur targets the digit loop, and anything
    // else is an analyze-time arity error, never a shape.
    // Exactly one probe `(get t key)` among the inner lets; the
    // table binding is the one it reads.
    let mut probe: Option<(usize, &DirectCall, &Expr, usize)> = None;
    for (i, (_, init)) in l_bindings.iter().enumerate() {
        let Expr::DirectNative(get) = init else {
            continue;
        };
        if crate::vm_ops::core_name(get) != Some("get") {
            continue;
        }
        let [Expr::Local(t), key] = get.args.as_slice() else {
            continue;
        };
        if probe.replace((i, get, key, *t)).is_some() {
            return None;
        }
    }
    let (dk_pos, get_call, key, table_idx) = probe?;
    Some((dk_pos, get_call, key, table_idx, l_bindings, l_recur))
}

/// A probe-table builder head: a `j0`/`c0`/empty-map loop.
/// Returns the inits and the loop body.
fn probe_table_head(table_init: &Expr) -> Option<(&Expr, &Expr, &[Expr])> {
    let Expr::Loop {
        bindings: t_bindings,
        body: t_body,
    } = table_init
    else {
        return None;
    };
    let [
        (Pattern::Symbol(_), j0),
        (Pattern::Symbol(_), c0),
        (Pattern::Symbol(_), m0),
    ] = t_bindings.as_slice()
    else {
        return None;
    };
    let Expr::MapLit(pairs, None) = m0 else {
        return None;
    };
    if !pairs.is_empty() {
        return None;
    }
    Some((j0, c0, t_body))
}

/// A probe-table builder test: `(if (>= j q) acc (recur ...))`
/// (test flipped). Returns the call, the bound, the recur
/// args, and the term.
fn probe_table_test(t_body: &[Expr], l: usize) -> Option<(&DirectCall, &Expr, &[Expr], &Expr)> {
    let [
        Expr::If {
            test: t_test,
            then: t_then,
            els: t_els,
        },
    ] = t_body
    else {
        return None;
    };
    let Expr::DirectNative(t_ge) = t_test.as_ref() else {
        return None;
    };
    if crate::vm_ops::core_name(t_ge) != Some(">=") {
        return None;
    }
    let [Expr::Local(tj), q] = t_ge.args.as_slice() else {
        return None;
    };
    if *tj != l {
        return None;
    }
    let (t_recur, t_term, table_twt) = match (t_then.as_ref(), t_els.as_ref()) {
        (Expr::Recur(args), term) => (args, term, false),
        (term, Expr::Recur(args)) => (args, term, true),
        _ => return None,
    };
    if !table_twt {
        return None;
    }
    Some((t_ge, q, t_recur, t_term))
}

/// Probe-table builder steps: `(inc j)`, `(rem (* c g) p)`,
/// and `(assoc t c j)`. Returns the calls plus `g` and `p`.
fn probe_table_steps<'e>(
    t_recur: &'e [Expr],
    t_term: &'e Expr,
    l: usize,
) -> Option<(
    &'e DirectCall,
    &'e DirectCall,
    &'e DirectCall,
    &'e DirectCall,
    &'e Expr,
    &'e Expr,
)> {
    // Three steps: the recur targets the table loop, and anything
    // else is an analyze-time arity error, never a shape.
    let (j_step, c_step, t_step) = (&t_recur[0], &t_recur[1], &t_recur[2]);
    let Expr::DirectNative(inc) = j_step else {
        return None;
    };
    if crate::vm_ops::core_name(inc) != Some("inc") {
        return None;
    }
    let [Expr::Local(ij)] = inc.args.as_slice() else {
        return None;
    };
    if *ij != l {
        return None;
    }
    let Expr::DirectNative(rem) = c_step else {
        return None;
    };
    if crate::vm_ops::core_name(rem) != Some("rem") {
        return None;
    }
    let [Expr::DirectNative(mul), p] = rem.args.as_slice() else {
        return None;
    };
    if crate::vm_ops::core_name(mul) != Some("*") {
        return None;
    }
    let [Expr::Local(mc), g] = mul.args.as_slice() else {
        return None;
    };
    if *mc != l + 1 {
        return None;
    }
    let Expr::DirectNative(assoc) = t_step else {
        return None;
    };
    if crate::vm_ops::core_name(assoc) != Some("assoc") {
        return None;
    }
    let [Expr::Local(at), Expr::Local(ak), Expr::Local(av)] = assoc.args.as_slice() else {
        return None;
    };
    if *at != l + 2 || *ak != l + 1 || *av != l {
        return None;
    }
    let Expr::Local(t_term) = t_term else {
        return None;
    };
    if *t_term != l + 2 {
        return None;
    }
    Some((inc, rem, mul, assoc, g, p))
}

/// Whether the table stays unread everywhere but the probe
/// (its own init is exempt: the table is unbound there, and
/// the loop's counter reuses the index, so it cannot reference
/// it).
#[allow(clippy::too_many_arguments)]
fn probe_no_table(
    bindings: &[(Pattern, Expr)],
    table_pos: usize,
    d_bindings: &[(Pattern, Expr)],
    d_test: &Expr,
    key: &Expr,
    l_bindings: &[(Pattern, Expr)],
    dk_pos: usize,
    l_recur: &[Expr],
    base: usize,
) -> Option<()> {
    let vis = base + bindings.len() + 16;
    let no_table = |e: &Expr| !crate::vm_live::may_read(e, base, vis, base + table_pos);
    for (i, (_, init)) in bindings.iter().enumerate() {
        if i != table_pos && !no_table(init) {
            return None;
        }
    }
    for (_, init) in d_bindings.iter() {
        if !no_table(init) {
            return None;
        }
    }
    if !no_table(d_test) || !no_table(key) {
        return None;
    }
    for (i, (_, init)) in l_bindings.iter().enumerate() {
        if i != dk_pos && !no_table(init) {
            return None;
        }
    }
    for arg in l_recur.iter() {
        if !no_table(arg) {
            return None;
        }
    }
    Some(())
}

pub(crate) fn probe_table_shape<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    base: usize,
) -> Option<ProbeTable<'e>> {
    let (digit, d_bindings, d_body) = probe_let_head(bindings, body)?;
    // The digit loop's vars sit past the let's own.
    let d = base + bindings.len();
    let (d_test, d_ge, e, d_then, d_els) = probe_digit_test(d_body, d)?;
    // The recur runs under one inner let holding the probe;
    // the other branch answers the accumulator directly.
    let (l_bindings, l_body, d_term, digit_twt) = probe_term_split(d_then, d_els)?;
    let Expr::Local(d_term) = d_term else {
        return None;
    };
    if *d_term != d + 1 {
        return None;
    }
    let k0 = &d_bindings[0].1;
    let (dk_pos, get_call, key, table_idx, l_bindings, l_recur) =
        probe_recur_scan(l_bindings, l_body)?;
    if table_idx < base || table_idx >= base + bindings.len() {
        return None;
    }
    let table_pos = table_idx - base;
    // The table binding builds the geometric progression.
    let (j0, c0, t_body) = probe_table_head(&bindings[table_pos].1)?;
    // The table loop's vars sit past the let's earlier bindings.
    let l = base + table_pos;
    let (t_ge, q, t_recur, t_term) = probe_table_test(t_body, l)?;
    let (inc, rem, mul, assoc, g, p) = probe_table_steps(t_recur, t_term, l)?;
    probe_no_table(
        bindings, table_pos, d_bindings, d_test, key, l_bindings, dk_pos, l_recur, base,
    )?;
    let mut linits = Vec::with_capacity(l_bindings.len());
    for (i, (_, init)) in l_bindings.iter().enumerate() {
        linits.push(if i == dk_pos { None } else { Some(init) });
    }
    let mut steps = Vec::with_capacity(4);
    for arg in l_recur.iter() {
        steps.push(arg);
    }
    Some(ProbeTable {
        table_pos,
        j0,
        c0,
        q,
        g,
        p,
        digit,
        k0,
        dxinits: [&d_bindings[1].1, &d_bindings[2].1, &d_bindings[3].1],
        e,
        digit_test: d_test,
        digit_twt,
        key,
        linits,
        dk_pos,
        steps,
        sites: vec![t_ge, inc, rem, mul, assoc, d_ge, get_call],
    })
}

/// Whether an `i64` product fits an `i64` (a probe-table scan
/// step the checked `*` would promote or throw on fails closed).
fn table_probe_fits(a: i64, b: i64) -> bool {
    (a as i128 * b as i128) <= i64::MAX as i128 && (a as i128 * b as i128) >= i64::MIN as i128
}

/// A probe-table scan: the last `j` in `j0..q` whose
/// `rem`-stepped value equals `target` (`None` for a miss, like
/// `get`). The products fit by [`table_probe_fits`], and `p` is
/// neither `0` nor `-1`, so every step is exact.
pub(crate) fn table_probe_scan(
    j0: i64,
    q: i64,
    c0: i64,
    g: i64,
    p: i64,
    target: i64,
) -> Option<i64> {
    let mut hit = None;
    let mut j = j0;
    let mut cur = c0;
    while j < q {
        if cur == target {
            hit = Some(j);
        }
        cur = ((cur as i128 * g as i128) % p as i128) as i64;
        j += 1;
    }
    hit
}

/// A matched memoizable recursion (see `memo_rec_shape`): a pure
/// body over params that re-enters through one var.
pub(crate) struct MemoRec<'e> {
    pub(crate) self_var: clj_value::Var,
    sites: Vec<&'e DirectCall>,
}

/// Whether a core op is pure (total over values, no effects, no
/// handles): the memoization allowlist. Anything else runs
/// unmemoized.
fn memo_pure_op(name: &str) -> bool {
    // A table, not an or-pattern: every alternative line of the
    // pattern form would need its own hit, while the scan stays
    // one covered line (compile-time only, never hot).
    const OPS: &[&str] = &[
        "+",
        "-",
        "*",
        "/",
        "inc",
        "dec",
        "quot",
        "rem",
        "mod",
        "=",
        "not=",
        "<",
        ">",
        "<=",
        ">=",
        "==",
        "not",
        "nil?",
        "some?",
        "true?",
        "false?",
        "zero?",
        "pos?",
        "neg?",
        "even?",
        "odd?",
        "int?",
        "integer?",
        "number?",
        "string?",
        "keyword?",
        "symbol?",
        "char?",
        "boolean?",
        "fn?",
        "ifn?",
        "sequential?",
        "associative?",
        "map?",
        "vector?",
        "set?",
        "list?",
        "coll?",
        "counted?",
        "seq?",
        "min",
        "max",
        "bit-and",
        "bit-or",
        "bit-xor",
        "bit-not",
        "bit-shift-left",
        "bit-shift-right",
        "unsigned-bit-shift-right",
        "bit-clear",
        "bit-set",
        "bit-flip",
        "bit-test",
        "char",
        "int",
        "long",
        "double",
        "float",
        "short",
        "byte",
        "boolean",
        "str",
        "concat",
        "vec",
        "vector",
        "list",
        "cons",
        "conj",
        "assoc",
        "dissoc",
        "assoc-in",
        "get-in",
        "get",
        "nth",
        "count",
        "empty?",
        "not-empty",
        "first",
        "second",
        "rest",
        "next",
        "peek",
        "pop",
        "keys",
        "vals",
        "seq",
        "identity",
    ];
    OPS.contains(&name)
}

/// Match a memoizable recursive body: structural forms over
/// locals and literals, pure core calls (collected as sites),
/// and general invokes through exactly one var with at least
/// two call sites (branching recursion recomputes). Anything
/// else — host calls, higher-order natives, closed-over fns,
/// mutation, IO, time, randomness, bindings, traps — declines.
/// A `memo_rec_shape` walk: bypassed op sites, the single
/// self var, and the self-call count.
struct MemoWalk<'e> {
    sites: Vec<&'e DirectCall>,
    var: Option<&'e clj_value::Var>,
    calls: usize,
}

/// Whether every form walks memo-clean (see `memo_walk`).
fn memo_all<'e>(items: &'e [Expr], w: &mut MemoWalk<'e>) -> bool {
    items.iter().all(|e| memo_walk(e, w))
}

/// Whether every binding init walks memo-clean.
fn memo_all_inits<'e>(bindings: &'e [(Pattern, Expr)], w: &mut MemoWalk<'e>) -> bool {
    bindings.iter().all(|(_, init)| memo_walk(init, w))
}

/// Whether every map pair walks memo-clean.
fn memo_all_pairs<'e>(pairs: &'e [(Expr, Expr)], w: &mut MemoWalk<'e>) -> bool {
    pairs
        .iter()
        .all(|(k, v)| memo_walk(k, w) && memo_walk(v, w))
}

/// One `memo_walk` branching form: `None` for any other form.
fn memo_walk_branch<'e>(e: &'e Expr, w: &mut MemoWalk<'e>) -> Option<bool> {
    match e {
        Expr::If { test, then, els } => {
            Some(memo_walk(test, w) && memo_walk(then, w) && memo_walk(els, w))
        }
        Expr::Do(body) => Some(memo_all(body, w)),
        Expr::Let { bindings, body } => Some(memo_all_inits(bindings, w) && memo_all(body, w)),
        Expr::Loop { bindings, body } => Some(memo_all_inits(bindings, w) && memo_all(body, w)),
        _ => None,
    }
}

/// One `memo_walk` direct call: a pure core op over clean args.
fn memo_walk_native<'e>(call: &'e DirectCall, w: &mut MemoWalk<'e>) -> bool {
    match crate::vm_ops::core_name(call) {
        Some(name) if memo_pure_op(name) => {
            w.sites.push(call);
            memo_all(&call.args, w)
        }
        _ => false,
    }
}

/// One `memo_walk` invoke: the single self var over clean args.
fn memo_walk_invoke<'e>(head: &'e Expr, args: &'e [Expr], w: &mut MemoWalk<'e>) -> bool {
    let Expr::Global(v) = head else {
        return false;
    };
    match w.var {
        None => w.var = Some(v),
        Some(u) if u.id == v.id => {}
        Some(_) => return false,
    }
    w.calls += 1;
    memo_all(args, w)
}

/// Whether `e` is memo-clean: atoms, branches, plain literals,
/// pure core ops, and invokes of the single self var (anything
/// else declines).
fn memo_walk<'e>(e: &'e Expr, w: &mut MemoWalk<'e>) -> bool {
    if let Some(out) = memo_walk_branch(e, w) {
        return out;
    }
    match e {
        Expr::Local(_) | Expr::Literal(_) | Expr::Quote(_) | Expr::VarRef(_) => true,
        Expr::Recur(args) => memo_all(args, w),
        Expr::VecLit(items, None) => memo_all(items, w),
        Expr::SetLit(items, None) => memo_all(items, w),
        Expr::MapLit(pairs, None) => memo_all_pairs(pairs, w),
        Expr::DirectNative(call) => memo_walk_native(call, w),
        Expr::Invoke { head, args, .. } => memo_walk_invoke(head, args, w),
        _ => false,
    }
}

fn memo_rec_shape<'e>(body: &'e [Expr]) -> Option<MemoRec<'e>> {
    let mut w = MemoWalk {
        sites: Vec::new(),
        var: None,
        calls: 0,
    };
    if !memo_all(body, &mut w) {
        return None;
    }
    if w.calls < 2 {
        return None;
    }
    Some(MemoRec {
        self_var: w.var?.clone(),
        sites: w.sites,
    })
}

/// Match a memoizable arity: a pure branching body with no
/// enclosing reads and no `:or` defaults (whose effects would
/// skip on hits).
pub(crate) fn memo_rec_match(arity: &Arity, base: usize) -> Option<MemoRec<'_>> {
    let shape = memo_rec_shape(&arity.body)?;
    let pats: Vec<&Pattern> = arity.fixed.iter().chain(arity.rest.iter()).collect();
    let total: usize = pats.iter().map(|p| pattern_count(p)).sum();
    if !crate::vm_live::free_enclosing(&arity.body, &pats, total, base).is_empty() {
        return None;
    }
    if pats.iter().any(|p| crate::vm_live::has_defaults(p)) {
        return None;
    }
    Some(shape)
}

/// A memoized recursion's table: results by params under the
/// recorded code, disabled past capacity (bounded waste for
/// recomputation-free shapes).
pub(crate) struct MemoRecTable {
    pub(crate) map: std::collections::HashMap<Vec<Value>, Value, clj_value::FxBuildHasher>,
    code: Option<Arc<[Arity]>>,
}

impl MemoRecTable {
    pub(crate) fn new() -> Self {
        MemoRecTable {
            map: std::collections::HashMap::with_hasher(clj_value::FxBuildHasher::default()),
            code: None,
        }
    }
}

/// A backtracker guard key: the column, the row, an int, or int
/// arithmetic over them (`inc`/`dec` normalize to `+`/`-` one).
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum QueenKey {
    Col,
    Row,
    Lit(i64),
    Arith(QueenOp, Box<QueenKey>, Box<QueenKey>),
}

/// A guard key's integer op.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum QueenOp {
    Add,
    Sub,
    Mul,
    Quot,
    Rem,
}

/// Match a guard key over row `r` and column `c` (`inc`/`dec`
/// normalize; anything else declines).
/// One `queen_key_match` operator name as a checked op.
fn queen_op(op: &str) -> Option<QueenOp> {
    match op {
        "+" => Some(QueenOp::Add),
        "-" => Some(QueenOp::Sub),
        "*" => Some(QueenOp::Mul),
        "quot" => Some(QueenOp::Quot),
        "rem" => Some(QueenOp::Rem),
        _ => None,
    }
}

/// One `queen_key_match` arithmetic call: `inc`/`dec` or a
/// two-arg checked op over matched keys.
fn queen_key_call(call: &DirectCall, r: usize, c: usize) -> Option<QueenKey> {
    let name = crate::vm_ops::core_name(call)?;
    match (name, call.args.as_slice()) {
        ("inc", [x]) => Some(QueenKey::Arith(
            QueenOp::Add,
            Box::new(queen_key_match(x, r, c)?),
            Box::new(QueenKey::Lit(1)),
        )),
        ("dec", [x]) => Some(QueenKey::Arith(
            QueenOp::Sub,
            Box::new(queen_key_match(x, r, c)?),
            Box::new(QueenKey::Lit(1)),
        )),
        (op, [a, b]) => Some(QueenKey::Arith(
            queen_op(op)?,
            Box::new(queen_key_match(a, r, c)?),
            Box::new(queen_key_match(b, r, c)?),
        )),
        _ => None,
    }
}

fn queen_key_match(e: &Expr, r: usize, c: usize) -> Option<QueenKey> {
    match e {
        Expr::Local(i) if *i == c => Some(QueenKey::Col),
        Expr::Local(i) if *i == r => Some(QueenKey::Row),
        Expr::Literal(Value::Int(n)) => Some(QueenKey::Lit(*n)),
        Expr::DirectNative(call) => queen_key_call(call, r, c),
        _ => None,
    }
}

/// One `queen_key_eval` arithmetic step, with Clojure's overflow
/// and divide-by-zero errors.
#[inline]
fn queen_arith(op: &QueenOp, x: i64, y: i64) -> Result<i64, NativeError> {
    let over = || NativeError::new(ThrowClass::ArithmeticException, "long overflow".to_owned());
    let div0 = || NativeError::new(ThrowClass::ArithmeticException, "/ by zero".to_owned());
    match op {
        QueenOp::Add => x.checked_add(y).ok_or_else(over),
        QueenOp::Sub => x.checked_sub(y).ok_or_else(over),
        QueenOp::Mul => x.checked_mul(y).ok_or_else(over),
        QueenOp::Quot => {
            if y == 0 {
                return Err(div0());
            }
            x.checked_div(y).ok_or_else(over)
        }
        QueenOp::Rem => {
            if y == 0 {
                return Err(div0());
            }
            x.checked_rem(y).ok_or_else(over)
        }
    }
}

/// Evaluate a guard key with checked arithmetic, throwing exactly
/// like the ordinary ops (`long overflow`, `/ by zero`).
fn queen_key_eval(k: &QueenKey, r: i64, c: i64) -> Result<i64, NativeError> {
    match k {
        QueenKey::Col => Ok(c),
        QueenKey::Row => Ok(r),
        QueenKey::Lit(n) => Ok(*n),
        QueenKey::Arith(op, a, b) => {
            let (x, y) = (queen_key_eval(a, r, c)?, queen_key_eval(b, r, c)?);
            queen_arith(op, x, y)
        }
    }
}

/// A keyword field read `(:kw node)` over one local.
fn kd_field(e: &Expr, node: usize) -> Option<clj_value::Keyword> {
    let Expr::Invoke { head, args, .. } = e else {
        return None;
    };
    let Expr::Literal(Value::Keyword(kw)) = head.as_ref() else {
        return None;
    };
    let [Expr::Local(n)] = args.as_slice() else {
        return None;
    };
    if *n != node {
        return None;
    }
    Some(kw.clone())
}

/// A matched kd-visit range search (see `kd_visit_shape`):
/// params `[node q0 q1 q2 q3 b0 b1 b2 b3]`, a disjoint prune, an
/// inside report, a point leaf, and a split visit over two arms
/// with per-child bound updates.
pub(crate) struct KdVisit<'e> {
    pub(crate) self_var: Var,
    disj_var: Var,
    ins_var: Var,
    pub(crate) rep_var: Var,
    pub(crate) leaf_kw: clj_value::Keyword,
    pub(crate) pt_kw: clj_value::Keyword,
    pub(crate) split_kw: clj_value::Keyword,
    pub(crate) axis_kw: clj_value::Keyword,
    pub(crate) arms: [[KdArm; 2]; 2],
    sites: Vec<&'e DirectCall>,
}

/// One arm child: its field plus its `(bound slot, s2 or
/// `(inc s2)`)` updates (`true` = incremented).
pub(crate) struct KdArm {
    pub(crate) kid_kw: clj_value::Keyword,
    pub(crate) updates: Vec<(usize, bool)>,
}

/// Match `(D x-bounds y-bounds)` with the exact bound slots for
/// one axis pair through a single helper var.
fn kd_axis_call(e: &Expr, base: usize, off: usize, var: &mut Option<Var>) -> Option<()> {
    let Expr::Invoke { head, args, .. } = e else {
        return None;
    };
    let Expr::Global(v) = head.as_ref() else {
        return None;
    };
    match var {
        None => *var = Some(v.clone()),
        Some(u) if u.id == v.id => {}
        Some(_) => return None,
    }
    let [b0, b1, q0, q1] = args.as_slice() else {
        return None;
    };
    let slots = [b0, b1, q0, q1].map(|a| match a {
        Expr::Local(i) => Some(*i),
        _ => None,
    });
    let [Some(a), Some(b), Some(c), Some(d)] = slots else {
        return None;
    };
    if (a, b, c, d)
        != (
            base + 5 + off,
            base + 6 + off,
            base + 1 + off,
            base + 2 + off,
        )
    {
        return None;
    }
    Some(())
}

/// Unroll a two-test `or`/`and` over the axis pairs (anything
/// else declines).
fn kd_axis_tests(e: &Expr, base: usize, orred: bool) -> Option<Var> {
    let mut var: Option<Var> = None;
    let mut arms: Vec<&Expr> = Vec::new();
    let mut cur = e;
    loop {
        if orred {
            let Some((a, els, g)) = fill_or_shape(cur) else {
                arms.push(cur);
                break;
            };
            if fill_local(els) == Some(g) {
                return None;
            }
            arms.push(a);
            cur = els;
        } else {
            let Some((a, b)) = cmp_and_shape(cur) else {
                arms.push(cur);
                break;
            };
            arms.push(a);
            cur = b;
        }
    }
    let [x, y] = arms.as_slice() else {
        return None;
    };
    kd_axis_call(x, base, 0, &mut var)?;
    kd_axis_call(y, base, 2, &mut var)?;
    var
}

/// Match the point leaf `(let [[x y] (:pt node)] (if (and
/// (<= q0 (* 2 x) q1) (<= q2 (* 2 y) q3)) [[x y]] []))`: the
/// destructure binds two fresh locals, used consistently.
/// One `kd_leaf_shape` axis check: `(<= lo (* 2 v) hi)` over
/// the query slots, returning the point slot.
fn kd_leaf_axis<'e>(
    le: &'e Expr,
    qi: usize,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<usize> {
    let le_call = core_call(le, "<=", 3)?;
    // Three args: `core_call` pinned the arity.
    let (lo, mid, hi) = (&le_call.args[0], &le_call.args[1], &le_call.args[2]);
    if fill_local(lo)? != base + 1 + 2 * qi || fill_local(hi)? != base + 2 + 2 * qi {
        return None;
    }
    let mul = core_call(mid, "*", 2)?;
    sites.push(mul);
    let var = match mul.args.as_slice() {
        [Expr::Literal(Value::Int(2)), v] | [v, Expr::Literal(Value::Int(2))] => v,
        _ => return None,
    };
    let v = fill_local(var)?;
    if v < base + 9 {
        return None;
    }
    sites.push(le_call);
    Some(v)
}

/// A `kd_leaf_shape` emit: `[[x y]]` on hit, `[]` on miss.
fn kd_leaf_emit(then: &Expr, els: &Expr, x: usize, y: usize) -> Option<()> {
    let Expr::VecLit(items, None) = then else {
        return None;
    };
    let [Expr::VecLit(pair, None)] = items.as_slice() else {
        return None;
    };
    let [Expr::Local(px), Expr::Local(py)] = pair.as_slice() else {
        return None;
    };
    if (*px, *py) != (x, y) {
        return None;
    }
    let Expr::VecLit(items, None) = els else {
        return None;
    };
    if !items.is_empty() {
        return None;
    }
    Some(())
}

fn kd_leaf_shape<'e>(
    e: &'e Expr,
    base: usize,
    node: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<clj_value::Keyword> {
    let Expr::Let { bindings, body } = e else {
        return None;
    };
    let [(Pattern::Vec(pat), init)] = bindings.as_slice() else {
        return None;
    };
    let [Pattern::Symbol(_), Pattern::Symbol(_)] = pat.fixed.as_slice() else {
        return None;
    };
    if pat.rest.is_some() || pat.as_sym.is_some() {
        return None;
    }
    let pt_kw = kd_field(init, node)?;
    let [b] = body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = b else {
        return None;
    };
    let (le0, le1) = cmp_and_shape(test)?;
    let mut xy: Option<(usize, usize)> = None;
    for (le, qi) in [(le0, 0), (le1, 1)] {
        let v = kd_leaf_axis(le, qi, base, sites)?;
        xy = match (xy, qi) {
            (None, 0) => Some((v, usize::MAX)),
            (Some((x, _)), 1) if v != x => Some((x, v)),
            _ => return None,
        };
    }
    // Both axes set distinct slots (anything else returned above).
    let (x, y) = xy?;
    kd_leaf_emit(then.as_ref(), els.as_ref(), x, y)?;
    Some(pt_kw)
}

/// Match one `(vec (concat L R))` arm's child call: the child
/// field plus bound updates over `s2` (`(inc s2)` allowed).
fn kd_arm_child<'e>(
    e: &'e Expr,
    base: usize,
    node: usize,
    self_id: u64,
    s2: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<KdArm> {
    let Expr::Invoke { head, args, .. } = e else {
        return None;
    };
    let Expr::Global(v) = head.as_ref() else {
        return None;
    };
    if v.id != self_id {
        return None;
    }
    let [kid, q0, q1, q2, q3, b0, b1, b2, b3] = args.as_slice() else {
        return None;
    };
    let kid_kw = kd_field(kid, node)?;
    for (q, slot) in [(q0, 1), (q1, 2), (q2, 3), (q3, 4)] {
        if fill_local(q)? != base + slot {
            return None;
        }
    }
    let mut updates: Vec<(usize, bool)> = Vec::new();
    for (i, b) in [b0, b1, b2, b3].into_iter().enumerate() {
        if fill_local(b) == Some(s2) {
            updates.push((i, false));
            continue;
        }
        if let Some(slot) = fill_local(b) {
            if slot != base + 5 + i {
                return None;
            }
            continue;
        }
        let inc = core_call(b, "inc", 1)?;
        // `(inc s2)`: `kd_else_s2` proved the arg a local and the
        // slot consistent across both arms.
        sites.push(inc);
        updates.push((i, true));
    }
    Some(KdArm { kid_kw, updates })
}

/// Match `(vec (concat L R))` over two self calls.
fn kd_arm_shape<'e>(
    e: &'e Expr,
    base: usize,
    node: usize,
    self_id: u64,
    s2: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<[KdArm; 2]> {
    let vec = core_call(e, "vec", 1)?;
    // One arg: `core_call` pinned the arity.
    let arg = &vec.args[0];
    let concat = core_call(arg, "concat", 2)?;
    // Two args: `core_call` pinned the arity.
    let (l, r) = (&concat.args[0], &concat.args[1]);
    sites.push(vec);
    sites.push(concat);
    let l = kd_arm_child(l, base, node, self_id, s2, sites)?;
    let r = kd_arm_child(r, base, node, self_id, s2, sites)?;
    Some([l, r])
}

/// Match the split visit `(let [s2 (* 2 (:split node))] (if
/// (zero? (:axis node)) arm0 arm1))`.
/// One `kd_else_shape` bound arg: an `(inc s)` or a fresh
/// local agrees with the `s2` slot (the fresh local the arms
/// read).
fn kd_else_slot(b: &Expr, base: usize, s2_slot: &mut Option<usize>) -> Option<()> {
    if let Some(inc) = core_call(b, "inc", 1) {
        let [Expr::Local(s)] = inc.args.as_slice() else {
            return None;
        };
        match *s2_slot {
            None => *s2_slot = Some(*s),
            Some(t) if t == *s => {}
            Some(_) => return None,
        }
    } else if let Some(s) = fill_local(b) {
        if s >= base + 9 {
            match *s2_slot {
                None => *s2_slot = Some(s),
                Some(t) if t == s => {}
                Some(_) => return None,
            }
        }
    }
    Some(())
}

/// A `kd_else_shape` `s2` slot: the fresh local both arms' bound
/// updates read.
fn kd_else_s2(then: &Expr, els: &Expr, base: usize) -> Option<usize> {
    let mut s2_slot: Option<usize> = None;
    for arm_e in [then, els] {
        let vec = core_call(arm_e, "vec", 1)?;
        // One arg: `core_call` pinned the arity.
        let arg = &vec.args[0];
        let concat = core_call(arg, "concat", 2)?;
        for call in concat.args.as_slice() {
            // Non-invokes decline in `kd_arm_child`; the slot scan
            // skips them.
            let Expr::Invoke { args, .. } = call else {
                continue;
            };
            for b in args.iter().skip(5) {
                kd_else_slot(b, base, &mut s2_slot)?;
            }
        }
    }
    s2_slot
}

fn kd_else_shape<'e>(
    parts: &KdElseParts<'e>,
    base: usize,
    node: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(clj_value::Keyword, clj_value::Keyword, [[KdArm; 2]; 2])> {
    let [(Pattern::Symbol(_), init)] = parts.bindings else {
        return None;
    };
    let mul = core_call(init, "*", 2)?;
    let split_e = match mul.args.as_slice() {
        [Expr::Literal(Value::Int(2)), s] | [s, Expr::Literal(Value::Int(2))] => s,
        _ => return None,
    };
    let split_kw = kd_field(split_e, node)?;
    sites.push(mul);
    let zero = core_call(parts.test, "zero?", 1)?;
    // One arg: `core_call` pinned the arity.
    let ax = &zero.args[0];
    let axis_kw = kd_field(ax, node)?;
    sites.push(zero);
    let s2 = kd_else_s2(parts.then, parts.els, base)?;
    let arms = [
        kd_arm_shape(parts.then, base, node, parts.var.id, s2, sites)?,
        kd_arm_shape(parts.els, base, node, parts.var.id, s2, sites)?,
    ];
    Some((split_kw, axis_kw, arms))
}

/// Match `(if T1 [] (if T2 (rep node) (if (:leaf node) leaf
/// else)))` over nine symbol params (anything else declines).
/// A build-time kd-visit match (see `aot_kern`): the visit shape
/// plus the report helper's keywords, its three helpers taken from
/// the program's own defns (`code_of` by var id).
pub(crate) fn kd_static_match<'e>(
    arity: &'e Arity,
    code_of: &dyn Fn(u64) -> Option<Arc<[Arity]>>,
) -> Option<(KdVisit<'e>, KdRepKws)> {
    let shape = kd_visit_shape(arity, 0)?;
    let dcode = code_of(shape.disj_var.id);
    let icode = code_of(shape.ins_var.id);
    let rcode = code_of(shape.rep_var.id);
    kd_disj_shape(kd_find_arity(&dcode, 4)?)?;
    kd_ins_shape(kd_find_arity(&icode, 4)?)?;
    let (kws, _) = kd_rep_shape(kd_find_arity(&rcode, 1)?, shape.rep_var.id)?;
    Some((shape, kws))
}

fn kd_visit_shape(arity: &Arity, base: usize) -> Option<KdVisit<'_>> {
    if arity.rest.is_some() {
        return None;
    }
    if arity.fixed.len() != 9 || !arity.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::If {
        test: t1,
        then: e1,
        els: r1,
    } = body
    else {
        return None;
    };
    let Expr::VecLit(items, None) = e1.as_ref() else {
        return None;
    };
    if !items.is_empty() {
        return None;
    }
    let Expr::If {
        test: t2,
        then: e2,
        els: r2,
    } = r1.as_ref()
    else {
        return None;
    };
    let Expr::If {
        test: t3,
        then: leaf,
        els,
    } = r2.as_ref()
    else {
        return None;
    };
    // The `:else` arm arrives as `(if <truthy> else nil)`.
    let Expr::If {
        test: etest,
        then: eelse,
        els: enil,
    } = els.as_ref()
    else {
        return None;
    };
    let Expr::Literal(etest) = etest.as_ref() else {
        return None;
    };
    if matches!(etest, Value::Nil | Value::Bool(false)) {
        return None;
    }
    let Expr::Literal(Value::Nil) = enil.as_ref() else {
        return None;
    };
    let els = eelse;
    let node = base;
    let disj_var = kd_axis_tests(t1.as_ref(), base, true)?;
    let ins_var = kd_axis_tests(t2.as_ref(), base, false)?;
    let Expr::Invoke { head, args, .. } = e2.as_ref() else {
        return None;
    };
    let Expr::Global(rep_var) = head.as_ref() else {
        return None;
    };
    let [Expr::Local(n)] = args.as_slice() else {
        return None;
    };
    if *n != node {
        return None;
    }
    let leaf_kw = kd_field(t3.as_ref(), node)?;
    let mut sites: Vec<&DirectCall> = Vec::new();
    let pt_kw = kd_leaf_shape(leaf.as_ref(), base, node, &mut sites)?;
    let rep_var = rep_var.clone();
    let parts = kd_self_var(els.as_ref())?;
    let (split_kw, axis_kw, arms) = kd_else_shape(&parts, base, node, &mut sites)?;
    Some(KdVisit {
        self_var: parts.var,
        disj_var,
        ins_var,
        rep_var,
        leaf_kw,
        pt_kw,
        split_kw,
        axis_kw,
        arms,
        sites,
    })
}

/// A kd else's deconstructed split visit (matched once, shared
/// by `kd_self_var` and `kd_else_shape`): the self var, the `s2`
/// bindings, and the axis if's test and arms.
struct KdElseParts<'e> {
    var: Var,
    bindings: &'e [(Pattern, Expr)],
    test: &'e Expr,
    then: &'e Expr,
    els: &'e Expr,
}

/// The recursion target: the first self call's head in the
/// else arms (every self call must target it).
fn kd_self_var<'e>(els: &'e Expr) -> Option<KdElseParts<'e>> {
    let Expr::Let { bindings, body } = els else {
        return None;
    };
    let [b] = body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = b else {
        return None;
    };
    let vec = core_call(then, "vec", 1)?;
    // One arg: `core_call` pinned the arity.
    let arg = &vec.args[0];
    let concat = core_call(arg, "concat", 2)?;
    // Two args: the first child call always exists.
    let l = &concat.args[0];
    let Expr::Invoke { head, .. } = l else {
        return None;
    };
    let Expr::Global(v) = head.as_ref() else {
        return None;
    };
    Some(KdElseParts {
        var: v.clone(),
        bindings: bindings.as_slice(),
        test,
        then,
        els,
    })
}

/// The serving arity of a helper's code (fixed symbols, no rest).
pub(crate) fn kd_find_arity(code: &Option<Arc<[Arity]>>, n: usize) -> Option<&Arity> {
    code.as_ref()?.iter().find(|a| {
        a.rest.is_none()
            && a.fixed.len() == n
            && a.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_)))
    })
}

/// A top-level helper's single body (`kd_find_arity` proved the
/// fixed symbol params).
fn kd_helper_body(arity: &Arity) -> Option<&Expr> {
    let [body] = arity.body.as_slice() else {
        return None;
    };
    Some(body)
}

/// Match `(or (and (some? hi) (< hi rl)) (and (some? lo) (>
/// lo rh)))` over `[lo hi rl rh]`: the bypassed op sites.
fn kd_disj_shape(arity: &Arity) -> Option<Vec<&DirectCall>> {
    let body = kd_helper_body(arity)?;
    let (a0, els, g) = fill_or_shape(body)?;
    if fill_local(els) == Some(g) {
        return None;
    }
    let (a0a, a0b) = cmp_and_shape(a0)?;
    let (a1a, a1b) = cmp_and_shape(els)?;
    let mut sites: Vec<&DirectCall> = Vec::new();
    kd_some_slot(a0a, 1, &mut sites)?;
    kd_cmp_slots(a0b, "<", 1, 2, &mut sites)?;
    kd_some_slot(a1a, 0, &mut sites)?;
    kd_cmp_slots(a1b, ">", 0, 3, &mut sites)?;
    Some(sites)
}

/// Match `(and (some? lo) (some? hi) (>= lo rl) (<= hi rh))`
/// over `[lo hi rl rh]`: the bypassed op sites.
/// Match `(some? v)` over the `slot` local, recording the site.
fn kd_some_slot<'e>(e: &'e Expr, slot: usize, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let sp = core_call(e, "some?", 1)?;
    if fill_local(&sp.args[0])? != slot {
        return None;
    }
    sites.push(sp);
    Some(())
}

/// Match `(op x y)` over the `s0`/`s1` locals, recording the site.
fn kd_cmp_slots<'e>(
    e: &'e Expr,
    op: &str,
    s0: usize,
    s1: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<()> {
    let cmp = core_call(e, op, 2)?;
    if fill_local(&cmp.args[0])? != s0 || fill_local(&cmp.args[1])? != s1 {
        return None;
    }
    sites.push(cmp);
    Some(())
}

fn kd_ins_shape(arity: &Arity) -> Option<Vec<&DirectCall>> {
    let body = kd_helper_body(arity)?;
    let mut arms: Vec<&Expr> = Vec::new();
    let mut cur = body;
    loop {
        let Some((a, b)) = cmp_and_shape(cur) else {
            arms.push(cur);
            break;
        };
        arms.push(a);
        cur = b;
    }
    let [a, b, c, d] = arms.as_slice() else {
        return None;
    };
    let mut sites: Vec<&DirectCall> = Vec::new();
    kd_some_slot(a, 0, &mut sites)?;
    kd_some_slot(b, 1, &mut sites)?;
    kd_cmp_slots(c, ">=", 0, 2, &mut sites)?;
    kd_cmp_slots(d, "<=", 1, 3, &mut sites)?;
    Some(sites)
}

/// A projected index key: the axis param, one-minus it, or a
/// literal index.
fn pt_nth2_key(key: &Expr, k: PtKey) -> Option<()> {
    match k {
        PtKey::Axis(a) => {
            if fill_local(key)? != a {
                return None;
            }
        }
        PtKey::Other(a) => {
            let sub = core_call(key, "-", 2)?;
            let [one, av] = call_args::<2>(sub)?;
            if !matches!(one, Expr::Literal(Value::Int(1))) || fill_local(av)? != a {
                return None;
            }
        }
        PtKey::Lit(n) => {
            if !matches!(key, Expr::Literal(Value::Int(m)) if *m == n) {
                return None;
            }
        }
    }
    Some(())
}

/// Match `(nth (nth pts i) k)` with exact slots (`k` is a
/// [`PtKey`]: a local, `(- 1 local)` or a literal).
fn pt_nth2(e: &Expr, pts: usize, i: usize, k: PtKey) -> Option<()> {
    let nth = core_call(e, "nth", 2)?;
    let [coll, key] = call_args::<2>(nth)?;
    let inner = core_call(coll, "nth", 2)?;
    let [pts_e, i_e] = call_args::<2>(inner)?;
    if fill_local(pts_e)? != pts || fill_local(i_e)? != i {
        return None;
    }
    pt_nth2_key(key, k)
}

/// A projected coordinate: the axis param, one-minus it, or a
/// literal index.
#[derive(Clone, Copy)]
enum PtKey {
    Axis(usize),
    Other(usize),
    Lit(i64),
}

/// A matched bisect helper (see `pt_bisect_shape`): top-level
/// `[pts idx ax]`, tuple sort plus subvec split.
pub(crate) struct PtBisect<'e> {
    sites: Vec<&'e DirectCall>,
}

/// Match `(if (<= (count idx) 1) [idx] (let [srt (vec
/// (sort-by (fn [i] [(nth (nth pts i) ax) (nth (nth pts i)
/// (- 1 ax)) i]) idx)) mid (quot (+ (count srt) 1) 2)]
/// [(subvec srt 0 mid) (subvec srt mid)]))` over slots 0..3.
/// A `pt_bisect_shape` guard: `(if (<= (count idx) 1) [idx]
/// ...)`.
fn pt_bisect_test<'e>(
    test: &'e Expr,
    then: &'e Expr,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<()> {
    let le = core_call(test, "<=", 2)?;
    let [cnt, one] = call_args::<2>(le)?;
    let count = core_call(cnt, "count", 1)?;
    if fill_local(&count.args[0])? != 1 {
        return None;
    }
    if !matches!(one, Expr::Literal(Value::Int(1))) {
        return None;
    }
    sites.push(le);
    sites.push(count);
    let Expr::VecLit(items, None) = then else {
        return None;
    };
    let [Expr::Local(n)] = items.as_slice() else {
        return None;
    };
    if *n != 1 {
        return None;
    }
    Some(())
}

/// A `pt_bisect_shape` sort: `(vec (sort-by keyfn idx))` with a
/// projected-coordinate keyfn.
fn pt_bisect_sort<'e>(srt_init: &'e Expr, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let srt_vec = core_call(srt_init, "vec", 1)?;
    let [srt_arg] = call_args::<1>(srt_vec)?;
    let sort = core_call(srt_arg, "sort-by", 2)?;
    let [keyfn_e, coll_e] = call_args::<2>(sort)?;
    if fill_local(coll_e)? != 1 {
        return None;
    }
    sites.push(srt_vec);
    sites.push(sort);
    // The keyfn nests in `srt`'s init (visible 3): `i` at 3.
    pt_sort_keys(fn1_body(keyfn_e)?, sites)
}

/// The `pt_bisect_sort` keyfn's body: `[(nth (nth pts i) ax)
/// (nth (nth pts i) (- 1 ax)) i]` with `i` at slot 3.
fn pt_sort_keys<'e>(kbody: &'e Expr, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let Expr::VecLit(keys, None) = kbody else {
        return None;
    };
    let [k0, k1, k2] = keys.as_slice() else {
        return None;
    };
    pt_nth2(k0, 0, 3, PtKey::Axis(2))?;
    pt_nth2(k1, 0, 3, PtKey::Other(2))?;
    if fill_local(k2)? != 3 {
        return None;
    }
    for nth in [k0, k1] {
        let outer = core_call(nth, "nth", 2)?;
        let inner = core_call(&outer.args[0], "nth", 2)?;
        sites.push(outer);
        sites.push(inner);
    }
    let sub = core_call(k1, "nth", 2)?;
    let sub = core_call(&sub.args[1], "-", 2)?;
    sites.push(sub);
    Some(())
}

/// A `pt_bisect_shape` midpoint: `(quot (+ (count srt) 1) 2)`.
fn pt_bisect_mid<'e>(mid_init: &'e Expr, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let quot = core_call(mid_init, "quot", 2)?;
    let [plus, two] = call_args::<2>(quot)?;
    let plus = core_call(plus, "+", 2)?;
    let [cnt, one] = call_args::<2>(plus)?;
    let count = core_call(cnt, "count", 1)?;
    if fill_local(&count.args[0])? != 3 {
        return None;
    }
    if !matches!(one, Expr::Literal(Value::Int(1))) {
        return None;
    }
    if !matches!(two, Expr::Literal(Value::Int(2))) {
        return None;
    }
    sites.push(quot);
    sites.push(plus);
    sites.push(count);
    Some(())
}

/// `pt_bisect_shape` splits: `[(subvec srt 0 mid) (subvec srt
/// mid)]`.
fn pt_bisect_splits<'e>(b: &'e Expr, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let Expr::VecLit(splits, None) = b else {
        return None;
    };
    let [l, r] = splits.as_slice() else {
        return None;
    };
    let sub = core_call(l, "subvec", 3)?;
    let [s, z, m] = call_args::<3>(sub)?;
    if fill_local(s)? != 3 || !matches!(z, Expr::Literal(Value::Int(0))) || fill_local(m)? != 4 {
        return None;
    }
    sites.push(sub);
    let sub = core_call(r, "subvec", 2)?;
    let [s, m] = call_args::<2>(sub)?;
    if fill_local(s)? != 3 || fill_local(m)? != 4 {
        return None;
    }
    sites.push(sub);
    Some(())
}

pub(crate) fn pt_bisect_shape(arity: &Arity) -> Option<PtBisect<'_>> {
    let body = kd_helper_body(arity)?;
    let Expr::If { test, then, els } = body else {
        return None;
    };
    let mut sites: Vec<&DirectCall> = Vec::new();
    pt_bisect_test(test, then.as_ref(), &mut sites)?;
    let Expr::Let { bindings, body } = els.as_ref() else {
        return None;
    };
    let [
        (Pattern::Symbol(_), srt_init),
        (Pattern::Symbol(_), mid_init),
    ] = bindings.as_slice()
    else {
        return None;
    };
    pt_bisect_sort(srt_init, &mut sites)?;
    pt_bisect_mid(mid_init, &mut sites)?;
    let [b] = body.as_slice() else {
        return None;
    };
    pt_bisect_splits(b, &mut sites)?;
    Some(PtBisect { sites })
}

/// A matched triangle helper (see `pt_triangle_shape`):
/// top-level `[pts idx]`, min/max over projected coordinates.
pub(crate) struct PtTriangle<'e> {
    /// The four extremum vars in xmin/xmax/ymin/ymax order.
    pub(crate) minmax: [Var; 4],
    sites: Vec<&'e DirectCall>,
}

/// Match `(map (fn [%] (nth (nth pts %) lit)) idx)`: the
/// projection keyfn over one coordinate.
fn pt_map_of<'e>(
    map_init: &'e Expr,
    coord: i64,
    pct: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<()> {
    let map = core_call(map_init, "map", 2)?;
    let [keyfn_e, coll_e] = call_args::<2>(map)?;
    if fill_local(coll_e)? != 1 {
        return None;
    }
    sites.push(map);
    let kbody = fn1_body(keyfn_e)?;
    // The keyfn nests in its map's init: `%` at `pct`.
    pt_nth2(kbody, 0, pct, PtKey::Lit(coord))?;
    let nth = core_call(kbody, "nth", 2)?;
    let inner = core_call(&nth.args[0], "nth", 2)?;
    sites.push(nth);
    sites.push(inner);
    Some(())
}

/// Match `(let [xs (map kx idx) ys (map ky idx) xmin (apply
/// a xs) xmax (apply b xs) ymin (apply c ys) ymax (apply d
/// ys) w (- xmax xmin) h (- ymax ymin)] [xmin ymin (+ xmax h
/// 1) ymin xmin (+ ymax w 1)])` over slots 0..10.
/// A `pt_triangle_shape` bounds let: the map/apply inits plus
/// the `w`/`h` forms. Returns the minmax vars and the forms.
fn pt_tri_bounds<'e>(
    bindings: &'e [(Pattern, Expr)],
    sites: &mut Vec<&'e DirectCall>,
) -> Option<([Var; 4], &'e Expr, &'e Expr)> {
    let [
        (Pattern::Symbol(_), xs),
        (Pattern::Symbol(_), ys),
        (Pattern::Symbol(_), xmin),
        (Pattern::Symbol(_), xmax),
        (Pattern::Symbol(_), ymin),
        (Pattern::Symbol(_), ymax),
        (Pattern::Symbol(_), w),
        (Pattern::Symbol(_), h),
    ] = bindings
    else {
        return None;
    };
    pt_map_of(xs, 0, 2, sites)?;
    pt_map_of(ys, 1, 3, sites)?;
    let minmax = [
        pt_apply_of(xmin, 2, sites)?,
        pt_apply_of(xmax, 2, sites)?,
        pt_apply_of(ymin, 3, sites)?,
        pt_apply_of(ymax, 3, sites)?,
    ];
    Some((minmax, w, h))
}

/// One `pt_triangle_shape` extent: `(- s0 s1)`.
fn pt_tri_sub<'e>(
    e: &'e Expr,
    s0: usize,
    s1: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<()> {
    let sub = core_call(e, "-", 2)?;
    let [a, b] = call_args::<2>(sub)?;
    if fill_local(a)? != s0 || fill_local(b)? != s1 {
        return None;
    }
    sites.push(sub);
    Some(())
}

/// One `pt_triangle_shape` corner: `(+ s0 s1 1)`.
fn pt_tri_plus<'e>(
    e: &'e Expr,
    s0: usize,
    s1: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<()> {
    let plus = core_call(e, "+", 3)?;
    let [a, x, one] = call_args::<3>(plus)?;
    if fill_local(a)? != s0 || fill_local(x)? != s1 || !matches!(one, Expr::Literal(Value::Int(1)))
    {
        return None;
    }
    sites.push(plus);
    Some(())
}

/// A `pt_triangle_shape` emit: `[xmin ymin (+ xmax h 1) ymin
/// xmin (+ ymax w 1)]`.
fn pt_tri_items<'e>(body: &'e [Expr], sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let [b] = body else {
        return None;
    };
    let Expr::VecLit(items, None) = b else {
        return None;
    };
    let [v0, v1, v2, v3, v4, v5] = items.as_slice() else {
        return None;
    };
    if fill_local(v0)? != 4 || fill_local(v1)? != 6 {
        return None;
    }
    pt_tri_plus(v2, 5, 9, sites)?;
    if fill_local(v3)? != 6 || fill_local(v4)? != 4 {
        return None;
    }
    pt_tri_plus(v5, 7, 8, sites)
}

pub(crate) fn pt_triangle_shape(arity: &Arity) -> Option<PtTriangle<'_>> {
    let body = kd_helper_body(arity)?;
    let Expr::Let { bindings, body } = body else {
        return None;
    };
    let mut sites: Vec<&DirectCall> = Vec::new();
    let (minmax, w, h) = pt_tri_bounds(bindings, &mut sites)?;
    pt_tri_sub(w, 5, 4, &mut sites)?;
    pt_tri_sub(h, 7, 6, &mut sites)?;
    pt_tri_items(body, &mut sites)?;
    Some(PtTriangle { minmax, sites })
}

/// A matched partition build (see `pt_build_shape`):
/// params `[pts idx]`, a point leaf, bisect classes, built kids,
/// and a count node.
pub(crate) struct PtBuild<'e> {
    pub(crate) self_var: Var,
    pub(crate) bisect_var: Var,
    pub(crate) tri_var: Var,
    pub(crate) leaf_keys: [Value; 3],
    pub(crate) leaf_flag: Value,
    pub(crate) leaf_count: Value,
    pub(crate) node_keys: [Value; 3],
    pub(crate) node_flag: Value,
    pub(crate) wleaf_kw: Value,
    sites: Vec<&'e DirectCall>,
}

/// Match the leaf `{:leaf bool :pt (nth pts (first idx))
/// :count int}` (keys in order, any literal flag/count).
fn pt_leaf_map<'e>(
    e: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<([Value; 3], Value, Value)> {
    let Expr::MapLit(pairs, None) = e else {
        return None;
    };
    let [(k0, v0), (k1, v1), (k2, v2)] = pairs.as_slice() else {
        return None;
    };
    let (Expr::Literal(k0), Expr::Literal(k1), Expr::Literal(k2)) = (k0, k1, k2) else {
        return None;
    };
    let Expr::Literal(flag) = v0 else {
        return None;
    };
    let nth = core_call(v1, "nth", 2)?;
    let [pts_e, fst_e] = call_args::<2>(nth)?;
    if fill_local(pts_e)? != base {
        return None;
    }
    let fst = core_call(fst_e, "first", 1)?;
    if fill_local(&fst.args[0])? != base + 1 {
        return None;
    }
    sites.push(nth);
    sites.push(fst);
    let Expr::Literal(count) = v2 else {
        return None;
    };
    Some((
        [k0.clone(), k1.clone(), k2.clone()],
        flag.clone(),
        count.clone(),
    ))
}

/// Match `(vec (mapcat (fn [c] (bisect pts c 1)) (bisect pts
/// idx 0)))`: the class computation through one bisect var.
fn pt_classes_shape<'e>(e: &'e Expr, base: usize, sites: &mut Vec<&'e DirectCall>) -> Option<Var> {
    let vec = core_call(e, "vec", 1)?;
    let [arg] = call_args::<1>(vec)?;
    let mapcat = core_call(arg, "mapcat", 2)?;
    let [bfn_e, bis0] = call_args::<2>(mapcat)?;
    sites.push(vec);
    sites.push(mapcat);
    // `c` nests in the classes init (visible base+2).
    let v = pt_bisect_call(fn1_body(bfn_e)?, base, base + 2, 1)?;
    let w = pt_bisect_call(bis0, base, base + 1, 0)?;
    (w.id == v.id).then(|| v.clone())
}

/// Match `(bisect p c n)`: a global fn of the `base` local, the
/// `c` local and the int literal `n`. The fn's var.
fn pt_bisect_call(e: &Expr, base: usize, c: usize, n: i64) -> Option<&Var> {
    let Expr::Invoke { head, args, .. } = e else {
        return None;
    };
    let (Expr::Global(v), [p_e, c_e, Expr::Literal(Value::Int(k))]) =
        (head.as_ref(), args.as_slice())
    else {
        return None;
    };
    (fill_local(p_e)? == base && fill_local(c_e)? == c && *k == n).then_some(v)
}

/// Match `(mapv (fn [c] (let [u (self pts c)] [(if (:leaf
/// u) nil (tri pts c)) u])) classes)`: built kids with
/// reported triangles.
/// A `pt_kids_shape` self call: `(let [u (self p c)] b)`
/// with `c` in the kids init (visible base+3). Returns the
/// recursion target (every build call must target it) and the
/// let's body.
fn pt_kids_call(kfn_e: &Expr, base: usize) -> Option<(Var, &Expr)> {
    let kbody = fn1_body(kfn_e)?;
    // `c` nests in the kids init (visible base+3), `u` past it.
    let Expr::Let { bindings, body } = kbody else {
        return None;
    };
    let [(Pattern::Symbol(_), init)] = bindings.as_slice() else {
        return None;
    };
    let Expr::Invoke { head, args, .. } = init else {
        return None;
    };
    let Expr::Global(v) = head.as_ref() else {
        return None;
    };
    let [p, c] = args.as_slice() else {
        return None;
    };
    if fill_local(p)? != base || fill_local(c)? != base + 3 {
        return None;
    }
    let [b] = body.as_slice() else {
        return None;
    };
    Some((v.clone(), b))
}

/// A `pt_kids_shape` triangle: `(if wleaf nil (tri p c))`
/// (allowing a one-form `do` around the call). Returns the
/// wleaf keyword and the triangle var.
fn pt_kids_tri(tri: &Expr, base: usize) -> Option<(clj_value::Keyword, Var)> {
    let Expr::If { test, then, els } = tri else {
        return None;
    };
    let Expr::Literal(Value::Nil) = then.as_ref() else {
        return None;
    };
    let wleaf = kd_field(test, base + 4)?;
    let els = match els.as_ref() {
        Expr::Do(inner) => match inner.as_slice() {
            [one] => one,
            _ => return None,
        },
        other => other,
    };
    let Expr::Invoke { head, args, .. } = els else {
        return None;
    };
    let Expr::Global(t) = head.as_ref() else {
        return None;
    };
    let [p, c] = args.as_slice() else {
        return None;
    };
    if fill_local(p)? != base || fill_local(c)? != base + 3 {
        return None;
    }
    Some((wleaf, t.clone()))
}

fn pt_kids_shape<'e>(
    e: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(Var, Var, Value)> {
    let mapv = core_call(e, "mapv", 2)?;
    let [kfn_e, coll_e] = call_args::<2>(mapv)?;
    if fill_local(coll_e)? != base + 2 {
        return None;
    }
    sites.push(mapv);
    let (self_var, b) = pt_kids_call(kfn_e, base)?;
    let Expr::VecLit(items, None) = b else {
        return None;
    };
    let [tri, u] = items.as_slice() else {
        return None;
    };
    if fill_local(u)? != base + 4 {
        return None;
    }
    let (wleaf, t) = pt_kids_tri(tri, base)?;
    Some((self_var, t, Value::Keyword(wleaf)))
}

/// Match `{:leaf bool :kids kids :count (count idx)}` (keys
/// in order, any literal flag).
fn pt_node_map<'e>(
    e: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<([Value; 3], Value)> {
    let Expr::MapLit(pairs, None) = e else {
        return None;
    };
    let [(k0, v0), (k1, v1), (k2, v2)] = pairs.as_slice() else {
        return None;
    };
    let (Expr::Literal(k0), Expr::Literal(k1), Expr::Literal(k2)) = (k0, k1, k2) else {
        return None;
    };
    let Expr::Literal(flag) = v0 else {
        return None;
    };
    if fill_local(v1)? != base + 3 {
        return None;
    }
    let count = core_call(v2, "count", 1)?;
    if fill_local(&count.args[0])? != base + 1 {
        return None;
    }
    sites.push(count);
    Some(([k0.clone(), k1.clone(), k2.clone()], flag.clone()))
}

/// Match `(if (= (count idx) 1) leaf (let [classes ... kids
/// ...] node))` over two symbol params (else declines).
pub(crate) fn pt_build_shape(arity: &Arity, base: usize) -> Option<PtBuild<'_>> {
    if arity.rest.is_some() {
        return None;
    }
    if arity.fixed.len() != 2 || !arity.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = body else {
        return None;
    };
    let mut sites: Vec<&DirectCall> = Vec::new();
    let eq = core_call(test, "=", 2)?;
    let [cnt, one] = call_args::<2>(eq)?;
    let count = core_call(cnt, "count", 1)?;
    if fill_local(&count.args[0])? != base + 1 {
        return None;
    }
    if !matches!(one, Expr::Literal(Value::Int(1))) {
        return None;
    }
    sites.push(eq);
    sites.push(count);
    let (leaf_keys, leaf_flag, leaf_count) = pt_leaf_map(then.as_ref(), base, &mut sites)?;
    let Expr::Let { bindings, body } = els.as_ref() else {
        return None;
    };
    let [(Pattern::Symbol(_), classes), (Pattern::Symbol(_), kids)] = bindings.as_slice() else {
        return None;
    };
    let bisect_var = pt_classes_shape(classes, base, &mut sites)?;
    let (self_var, tri_var, wleaf_kw) = pt_kids_shape(kids, base, &mut sites)?;
    let [b] = body.as_slice() else {
        return None;
    };
    let (node_keys, node_flag) = pt_node_map(b, base, &mut sites)?;
    Some(PtBuild {
        self_var,
        bisect_var,
        tri_var,
        leaf_keys,
        leaf_flag,
        leaf_count,
        node_keys,
        node_flag,
        wleaf_kw,
        sites,
    })
}

/// A fn-level kernel's ordinary road for one node: the compiled
/// body in a params-only frame (like the top call), or an AOT
/// rewrite's callback fn over the same params (see `aot_kern`).
#[derive(Clone)]
pub(crate) enum KernBody {
    Exec { body: Arc<Exec>, nregs: usize },
    Fn(Value),
}

impl KernBody {
    /// Run the ordinary body over `params`.
    pub(crate) fn run(&self, ev: &mut Evaluator, params: &[Value]) -> Result<Value, Signal> {
        match self {
            KernBody::Fn(f) => ev.call(f, params),
            KernBody::Exec { body, nregs } => {
                let mut regs = vec![Value::Nil; *nregs];
                regs[..params.len()].clone_from_slice(params);
                let mut frame = Frame {
                    regs: &mut regs,
                    up: &[],
                    rec: &[],
                };
                ev.guarded_call(|ev| body(ev, &mut frame))
            }
        }
    }
}

/// A native partition run: the points, map shapes, the
/// triangle fn vars, and the ordinary body for exotic nodes.
pub(crate) struct PtCtx {
    pub(crate) pts: Value,
    pub(crate) leaf_keys: [Value; 3],
    pub(crate) leaf_flag: Value,
    pub(crate) leaf_count: Value,
    pub(crate) node_keys: [Value; 3],
    pub(crate) node_flag: Value,
    pub(crate) wleaf: Value,
    pub(crate) body: KernBody,
}

/// Runtime-matched helper state: identity baselines, the
/// triangle's extremum vars, plus baked op sites.
struct PtHelpers {
    bisect: Option<Arc<[Arity]>>,
    tri: Option<Arc<[Arity]>>,
    minmax: Option<[Var; 4]>,
    sites: Vec<crate::vm_ops::Site>,
}

/// Whether a value is the named core native (entry-checked per
/// call, like a site).
fn pt_is_core(f: &Value, display: &str) -> bool {
    crate::ext::as_native(f).is_some_and(|n| &*n.display == display)
}

/// Whether two optional arity tables are the same tables (a
/// `pt_helpers` cache hit compares both pairs).
fn same_code_tables<T: ?Sized>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
        _ => false,
    }
}

/// Whether the cached `pt_helpers` minmax vars still resolve to the
/// core min/max pair.
fn pt_minmax_ok(ev: &mut Evaluator, minmax: &[Var; 4]) -> bool {
    for (v, want) in minmax.iter().zip([
        "clojure.core/min",
        "clojure.core/max",
        "clojure.core/min",
        "clojure.core/max",
    ]) {
        let root = ev.deref_var_cached(v.id, &v.sym);
        if !pt_is_core(&root, want) {
            return false;
        }
    }
    true
}

/// Resolve and shape-match the bisect/triangle helpers (cached
/// by code identity) and check the extremum vars still hold
/// core min/max in role order. Anything else declines.
fn pt_helpers(
    ev: &mut Evaluator,
    cache: &Mutex<PtHelpers>,
    bisect_var: &Var,
    tri_var: &Var,
) -> Option<()> {
    let broot = ev.deref_var_cached(bisect_var.id, &bisect_var.sym);
    let troot = ev.deref_var_cached(tri_var.id, &tri_var.sym);
    let bcode = crate::ext::as_closure(&broot).map(|c| Arc::clone(&c.arities));
    let tcode = crate::ext::as_closure(&troot).map(|c| Arc::clone(&c.arities));
    let mut h = cache.lock().unwrap_or_else(|e| e.into_inner());
    let hit = same_code_tables(&h.bisect, &bcode) && same_code_tables(&h.tri, &tcode);
    if !hit {
        let bsites = pt_bisect_shape(kd_find_arity(&bcode, 3)?)?;
        let tsites = pt_triangle_shape(kd_find_arity(&tcode, 2)?)?;
        h.bisect = bcode.clone();
        h.tri = tcode.clone();
        h.minmax = Some(tsites.minmax);
        h.sites = bsites
            .sites
            .iter()
            .chain(tsites.sites.iter())
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
    }
    if !sites_ok(&h.sites, ev) {
        return None;
    }
    let minmax = h.minmax.clone()?;
    if !pt_minmax_ok(ev, &minmax) {
        return None;
    }
    Some(())
}

/// Build a literal-ordered map (like `eval_pairs` over literal
/// keys: realized keys, last wins).
fn pt_map3(ev: &mut Evaluator, keys: &[Value; 3], vals: [&Value; 3]) -> Result<Value, Signal> {
    let mut out = Vec::with_capacity(3);
    for (k, v) in keys.iter().zip(vals) {
        out.push((crate::lazy::realize_key(ev, k)?, v.clone()));
    }
    Ok(Value::Map(Map::from_kvs_last_wins(out)))
}

/// Run the ordinary body over one exotic node in a synthesized
/// frame (params only, like the top call).
fn pt_body_fallback(ev: &mut Evaluator, ctx: &PtCtx, idx: &Value) -> Result<Value, Signal> {
    ctx.body.run(ev, &[ctx.pts.clone(), idx.clone()])
}

/// One native bisect over materialized index items: int
/// triples in order, a stable index sort, and two subvector
/// views over the sorted vector (like `subvec`).
fn pt_bisect_native(pts: &Vector, items: &[Value], ax: usize) -> Option<Vec<Value>> {
    // Short inputs wrap (the caller handles them); splits of two
    // or more always yield two non-empty views.
    debug_assert!(items.len() >= 2);
    let mut keys: Vec<(i64, i64, i64)> = Vec::with_capacity(items.len());
    for v in items {
        keys.push(pt_point(pts, v, ax)?);
    }
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&p| keys[p]);
    let sorted: Vec<Value> = order.iter().map(|&p| items[p].clone()).collect();
    let mid = sorted.len().div_ceil(2);
    let backing = Vector::from_vec(sorted);
    let l = clj_value::SubVectorValue::new(backing.clone(), 0, mid);
    let r = clj_value::SubVectorValue::new(backing, mid, items.len());
    Some(vec![
        Value::Extension(Arc::new(l)),
        Value::Extension(Arc::new(r)),
    ])
}

/// Materialize an index collection (vector or subvector view).
fn pt_items(idx: &Value) -> Option<Vec<Value>> {
    match idx {
        Value::Vector(v) => Some(v.iter().collect()),
        _ => crate::lazy::as_subvector(idx).map(|sv| sv.items()),
    }
}

/// Index `v`'s point in `pts` as `(axis ax, other axis, index)`
/// ints (`None`: not an int index of an int point).
fn pt_point(pts: &Vector, v: &Value, ax: usize) -> Option<(i64, i64, i64)> {
    let Value::Int(i) = v else {
        return None;
    };
    let Ok(j) = usize::try_from(*i) else {
        return None;
    };
    let pt = pts.get(j)?;
    let Value::Vector(ptv) = &pt else {
        return None;
    };
    let (Some(a), Some(b)) = (ptv.get_int(ax), ptv.get_int(1 - ax)) else {
        return None;
    };
    Some((a, b, *i))
}

/// Fold one point into `pt_triangle_native` bounds (strict wins
/// from the first point, like the `min`/`max` left fold: ties
/// keep the incumbent).
fn pt_native_fold(bounds: &mut Option<(i64, i64, i64, i64)>, x: i64, y: i64) {
    match bounds {
        None => *bounds = Some((x, x, y, y)),
        Some((xmin, xmax, ymin, ymax)) => {
            *xmin = (*xmin).min(x);
            *xmax = (*xmax).max(x);
            *ymin = (*ymin).min(y);
            *ymax = (*ymax).max(y);
        }
    }
}

/// One native triangle over index items the bisect already read
/// (int points): a single min/max pass plus the seven-element box
/// vector.
fn pt_triangle_native(pts: &Vector, items: &[Value]) -> Option<Value> {
    let mut bounds: Option<(i64, i64, i64, i64)> = None;
    for v in items {
        let (x, y, _) = pt_point(pts, v, 0)?;
        pt_native_fold(&mut bounds, x, y);
    }
    let (xmin, xmax, ymin, ymax) = bounds?;
    let w = xmax.checked_sub(xmin)?;
    let h = ymax.checked_sub(ymin)?;
    let x1 = xmax.checked_add(h)?.checked_add(1)?;
    let y1 = ymax.checked_add(w)?.checked_add(1)?;
    Some(Value::Vector(Vector::from_vec(vec![
        Value::Int(xmin),
        Value::Int(ymin),
        Value::Int(x1),
        Value::Int(ymin),
        Value::Int(xmin),
        Value::Int(y1),
    ])))
}

/// One native build level (guarded, like an ordinary call):
/// leaf, classes, kids, node — falling back per exotic node.
pub(crate) fn pt_build(ev: &mut Evaluator, ctx: &PtCtx, idx: &Value) -> Result<Value, Signal> {
    #[cfg(test)]
    PT_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ev.guarded_call(|ev| pt_build_inner(ev, ctx, idx))
}

/// One `pt_build_inner` leaf: the point map for a singleton.
fn pt_build_leaf(
    ev: &mut Evaluator,
    ctx: &PtCtx,
    ptsv: &Vector,
    items: &[Value],
    idx: &Value,
) -> Result<Value, Signal> {
    let Value::Int(j) = items[0] else {
        return pt_body_fallback(ev, ctx, idx);
    };
    let Ok(j) = usize::try_from(j) else {
        return pt_body_fallback(ev, ctx, idx);
    };
    let Some(pt) = ptsv.get(j) else {
        return pt_body_fallback(ev, ctx, idx);
    };
    pt_map3(ev, &ctx.leaf_keys, [&ctx.leaf_flag, &pt, &ctx.leaf_count])
}

/// `pt_build_inner` classes in mapcat order: bisect-0, then
/// bisect-1 per half. (`items` is never a singleton here (the
/// leaf took it), so bisect-0 always splits; empty regresses
/// like ordinary.)
fn pt_build_classes(ptsv: &Vector, items: &[Value], idx: &Value) -> Option<Vec<Value>> {
    let mut classes: Vec<Value> = Vec::new();
    if items.is_empty() {
        classes.push(idx.clone());
    } else {
        let halves = pt_bisect_native(ptsv, items, 0)?;
        for half in &halves {
            let half_items = pt_items(half)?;
            if half_items.len() <= 1 {
                classes.push(half.clone());
                continue;
            }
            classes.extend(pt_bisect_native(ptsv, &half_items, 1)?);
        }
    }
    Some(classes)
}

fn pt_build_inner(ev: &mut Evaluator, ctx: &PtCtx, idx: &Value) -> Result<Value, Signal> {
    let Value::Vector(ptsv) = &ctx.pts else {
        return pt_body_fallback(ev, ctx, idx);
    };
    let Some(items) = pt_items(idx) else {
        return pt_body_fallback(ev, ctx, idx);
    };
    if items.len() == 1 {
        return pt_build_leaf(ev, ctx, ptsv, &items, idx);
    }
    let Some(classes) = pt_build_classes(ptsv, &items, idx) else {
        return pt_body_fallback(ev, ctx, idx);
    };
    let mut kids: Vec<Value> = Vec::with_capacity(classes.len());
    for c in &classes {
        let u = pt_build(ev, ctx, c)?;
        let wleaf = crate::vm_intrinsics::get_of(&u, &ctx.wleaf, None).expect("pt kid map");
        let tri = if matches!(wleaf, Value::Nil | Value::Bool(false)) {
            // Classes are views of `idx` (see `pt_build_classes`).
            let c_items = pt_items(c).expect("pt class view");
            match pt_triangle_native(ptsv, &c_items) {
                Some(t) => t,
                None => return pt_body_fallback(ev, ctx, idx),
            }
        } else {
            Value::Nil
        };
        kids.push(Value::Vector(Vector::from_vec(vec![tri, u])));
    }
    let kids_v = Value::Vector(Vector::from_vec(kids));
    let count_v = Value::Int(items.len() as i64);
    pt_map3(ev, &ctx.node_keys, [&ctx.node_flag, &kids_v, &count_v])
}

/// Match `(apply f (map ...))`'s apply half: the fn var over
/// one map local.
fn pt_apply_of<'e>(e: &'e Expr, map_slot: usize, sites: &mut Vec<&'e DirectCall>) -> Option<Var> {
    let apply = core_call(e, "apply", 2)?;
    let [f_e, coll_e] = call_args::<2>(apply)?;
    let Expr::Global(v) = f_e else {
        return None;
    };
    if fill_local(coll_e)? != map_slot {
        return None;
    }
    sites.push(apply);
    Some(v.clone())
}

/// A matched accumulate (see `bw_accumulate_shape`): five
/// symbol params, pi/a/b writes with exact paths and sources.
pub(crate) struct BwAccumulate<'e> {
    /// Acc keys in pi/a-den/a-num/b-den/b-num order.
    pub(crate) keys: [Value; 5],
    /// The `+` vars (verified core at entry).
    plus_vars: Vec<Var>,
    sites: Vec<&'e DirectCall>,
}

/// Match `(reduce (fn [a x] BODY) INIT COLL)` with two symbol
/// params: the body plus init/coll.
fn bw_reduce<'e>(
    e: &'e Expr,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(&'e Expr, &'e Expr, &'e Expr)> {
    let red = core_call(e, "reduce", 3)?;
    let [f_e, init_e, coll_e] = call_args::<3>(red)?;
    sites.push(red);
    let Expr::Fn(fun) = f_e else {
        return None;
    };
    let [arity] = &fun.arities[..] else {
        return None;
    };
    if arity.rest.is_some() {
        return None;
    }
    let [Pattern::Symbol(_), Pattern::Symbol(_)] = arity.fixed.as_slice() else {
        return None;
    };
    let [fbody] = arity.body.as_slice() else {
        return None;
    };
    Some((fbody, init_e, coll_e))
}

/// Match `(nth (nth gam tt) i)` (`j` none) / `(nth (nth
/// (nth xi tt) i) j)` over known slots.
/// One `bw_gamut` single index: `(nth gam-coll i)` with coll
/// `(nth gam tt)`.
fn bw_gamut_1(coll: &Expr, last: &Expr, base: usize, tt: usize, i: usize) -> Option<()> {
    if fill_local(last)? != i {
        return None;
    }
    let inner = core_call(coll, "nth", 2)?;
    let [g, t] = call_args::<2>(inner)?;
    if fill_local(g)? != base + 3 || fill_local(t)? != tt {
        return None;
    }
    Some(())
}

/// One `bw_gamut` double index: `(nth xi-coll j)` with coll
/// `(nth (nth xi tt) i)`.
fn bw_gamut_2(coll: &Expr, last: &Expr, base: usize, tt: usize, i: usize, j: usize) -> Option<()> {
    if fill_local(last)? != j {
        return None;
    }
    let mid = core_call(coll, "nth", 2)?;
    let [coll2, ii] = call_args::<2>(mid)?;
    if fill_local(ii)? != i {
        return None;
    }
    let inner = core_call(coll2, "nth", 2)?;
    let [x, t] = call_args::<2>(inner)?;
    if fill_local(x)? != base + 4 || fill_local(t)? != tt {
        return None;
    }
    Some(())
}

fn bw_gamut(e: &Expr, base: usize, tt: usize, i: usize, j: Option<usize>) -> Option<()> {
    let nth = core_call(e, "nth", 2)?;
    let [coll, last] = call_args::<2>(nth)?;
    match j {
        None => bw_gamut_1(coll, last, base, tt, i),
        Some(j) => bw_gamut_2(coll, last, base, tt, i, j),
    }
}

/// Match `(update ac kw (fn [v] (mapv + v (nth gam 0))))`.
fn bw_pi_update<'e>(
    e: &'e Expr,
    base: usize,
    ac: usize,
    gam: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(Value, Var)> {
    let upd = core_call(e, "update", 3)?;
    let [who, kw_e, f_e] = call_args::<3>(upd)?;
    if fill_local(who)? != ac {
        return None;
    }
    let Expr::Literal(kw) = kw_e else {
        return None;
    };
    sites.push(upd);
    // `v` nests in the update (visible base+6).
    let plus_var = bw_add_first(fn1_body(f_e)?, base + 6, gam, sites)?;
    Some((kw.clone(), plus_var))
}

/// Match `(mapv + v (nth gam 0))` over the `v` and `gam` locals:
/// `+`'s var.
fn bw_add_first<'e>(
    e: &'e Expr,
    v: usize,
    gam: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<Var> {
    let mapv = core_call(e, "mapv", 3)?;
    let [plus_e, v_e, gam0] = call_args::<3>(mapv)?;
    let Expr::Global(p) = plus_e else {
        return None;
    };
    if p.sym.namespace() != Some("clojure.core") || p.sym.name() != "+" {
        return None;
    }
    if fill_local(v_e)? != v {
        return None;
    }
    let nth = core_call(gam0, "nth", 2)?;
    let [g, z] = call_args::<2>(nth)?;
    if fill_local(g)? != gam || !matches!(z, Expr::Literal(Value::Int(0))) {
        return None;
    }
    sites.push(mapv);
    sites.push(nth);
    Some(p.clone())
}

/// Match `(update-in base [kw idx...] + val)`: the key plus
/// index/value exprs (checked by the caller).
fn bw_update_in<'e>(
    e: &'e Expr,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(&'e Expr, &'e Value, &'e [Expr], &'e Expr, Var)> {
    let upd = core_call(e, "update-in", 4)?;
    let [who, path_e, f_e, val] = call_args::<4>(upd)?;
    let Expr::VecLit(items, None) = path_e else {
        return None;
    };
    let [kw_e, idx @ ..] = items.as_slice() else {
        return None;
    };
    let Expr::Literal(kw) = kw_e else {
        return None;
    };
    let Expr::Global(p) = f_e else {
        return None;
    };
    if p.sym.namespace() != Some("clojure.core") || p.sym.name() != "+" {
        return None;
    }
    let plus_var = p.clone();
    sites.push(upd);
    Some((who, kw, idx, val, plus_var))
}

/// Match the accumulate triple nest plus b nest (see
/// `bw_accumulate_shape` for slots): keys and plus vars.
/// A `bw_accumulate_shape` head: five symbol params, `(count
/// a)` plus the pi update. Returns the pi key, the a-nest,
/// and the let's body.
fn bw_acc_head<'e>(
    arity: &'e Arity,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
    plus_vars: &mut Vec<Var>,
) -> Option<(Value, &'e Expr, &'e [Expr])> {
    if arity.rest.is_some() {
        return None;
    }
    if arity.fixed.len() != 5 || !arity.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::Let {
        bindings,
        body: lbody,
    } = body
    else {
        return None;
    };
    let [
        (Pattern::Symbol(_), t_init),
        (Pattern::Symbol(_), ac1_init),
        (Pattern::Symbol(_), ac2_init),
    ] = bindings.as_slice()
    else {
        return None;
    };
    let count = core_call(t_init, "count", 1)?;
    if fill_local(&count.args[0])? != base + 2 {
        return None;
    }
    sites.push(count);
    let (k_pi, p_pi) = bw_pi_update(ac1_init, base, base, base + 3, sites)?;
    plus_vars.push(p_pi);
    Some((k_pi, ac2_init, lbody))
}

/// A `bw_accumulate_shape` a-outer: RFN [ac tt] at base+7 over
/// `(range (dec t))`. Returns the nest body.
fn bw_acc_a_outer<'e>(
    ac2_init: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<&'e Expr> {
    let (abody, ainit, acoll) = bw_reduce(ac2_init, sites)?;
    if fill_local(ainit)? != base + 6 {
        return None;
    }
    let (bslot, dec) = bw_range(acoll, sites)?;
    if bslot != base + 5 || !dec {
        return None;
    }
    Some(abody)
}

/// A `bw_accumulate_shape` a-mid: RFN2 [ac2 i] at base+9 over
/// `(range s)` plus the aden update. Returns the key and the
/// inner nest.
fn bw_acc_a_mid<'e>(
    abody: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
    plus_vars: &mut Vec<Var>,
) -> Option<(&'e Value, &'e Expr)> {
    let (mbody, minit, mcoll) = bw_reduce(abody, sites)?;
    if fill_local(minit)? != base + 7 {
        return None;
    }
    let (bslot, dec) = bw_range(mcoll, sites)?;
    if bslot != base + 1 || dec {
        return None;
    }
    let Expr::Let { bindings, body } = mbody else {
        return None;
    };
    let [(Pattern::Symbol(_), upd1)] = bindings.as_slice() else {
        return None;
    };
    let [inner] = body.as_slice() else {
        return None;
    };
    let (who, k_aden, idx, val, p_aden) = bw_update_in(upd1, sites)?;
    plus_vars.push(p_aden);
    if fill_local(who)? != base + 9 {
        return None;
    }
    let [i_e] = idx else {
        return None;
    };
    if fill_local(i_e)? != base + 10 {
        return None;
    }
    bw_gamut(val, base, base + 8, base + 10, None)?;
    Some((k_aden, inner))
}

/// A `bw_accumulate_shape` a-inner: RFN3 [mm j] at base+12 over
/// `(range s)` plus the anum update. Returns the key.
fn bw_acc_a_inner<'e>(
    inner: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
    plus_vars: &mut Vec<Var>,
) -> Option<&'e Value> {
    let (nbody, ninit, ncoll) = bw_reduce(inner, sites)?;
    if fill_local(ninit)? != base + 11 {
        return None;
    }
    let (bslot, dec) = bw_range(ncoll, sites)?;
    if bslot != base + 1 || dec {
        return None;
    }
    let (who, k_anum, idx, val, p_anum) = bw_update_in(nbody, sites)?;
    plus_vars.push(p_anum);
    if fill_local(who)? != base + 12 {
        return None;
    }
    let [i_e, j_e] = idx else {
        return None;
    };
    if fill_local(i_e)? != base + 10 || fill_local(j_e)? != base + 13 {
        return None;
    }
    bw_gamut(val, base, base + 8, base + 10, Some(base + 13))?;
    Some(k_anum)
}

/// A `bw_accumulate_shape` b-outer: BFN [ac tt] at base+8 over
/// `(range t)`. Returns the nest body.
fn bw_acc_b_outer<'e>(
    lbody: &'e [Expr],
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<&'e Expr> {
    let [b] = lbody else {
        return None;
    };
    let (bbody, binit, bcoll) = bw_reduce(b, sites)?;
    if fill_local(binit)? != base + 7 {
        return None;
    }
    let (bslot, dec) = bw_range(bcoll, sites)?;
    if bslot != base + 5 || dec {
        return None;
    }
    Some(bbody)
}

/// A `bw_accumulate_shape` obs index: `(nth obs tt)`.
fn bw_acc_obs<'e>(o_e: &'e Expr, base: usize, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let nth = core_call(o_e, "nth", 2)?;
    let [oo, tt_e] = call_args::<2>(nth)?;
    if fill_local(oo)? != base + 2 || fill_local(tt_e)? != base + 9 {
        return None;
    }
    sites.push(nth);
    Some(())
}

/// A `bw_accumulate_shape` b-mid: BFN2 [ac2 j] at base+10 over
/// `(range s)` plus the bnum update. Returns the key and the
/// bden form.
fn bw_acc_b_mid<'e>(
    bbody: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
    plus_vars: &mut Vec<Var>,
) -> Option<(&'e Value, &'e Expr)> {
    let (mbody, minit, mcoll) = bw_reduce(bbody, sites)?;
    if fill_local(minit)? != base + 8 {
        return None;
    }
    let (bslot, dec) = bw_range(mcoll, sites)?;
    if bslot != base + 1 || dec {
        return None;
    }
    let (who, k_bnum, idx, val, p_bnum) = bw_update_in(mbody, sites)?;
    plus_vars.push(p_bnum);
    let [j_e, o_e] = idx else {
        return None;
    };
    if fill_local(j_e)? != base + 11 {
        return None;
    }
    bw_acc_obs(o_e, base, sites)?;
    bw_gamut(val, base, base + 9, base + 11, None)?;
    Some((k_bnum, who))
}

/// A `bw_accumulate_shape` b-den: the bden update over the b-mid
/// form. Returns the key.
fn bw_acc_b_den<'e>(
    who: &'e Expr,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
    plus_vars: &mut Vec<Var>,
) -> Option<&'e Value> {
    let (who, k_bden, idx, val, p_bden) = bw_update_in(who, sites)?;
    plus_vars.push(p_bden);
    if fill_local(who)? != base + 10 {
        return None;
    }
    let [j_e] = idx else {
        return None;
    };
    if fill_local(j_e)? != base + 11 {
        return None;
    }
    bw_gamut(val, base, base + 9, base + 11, None)?;
    Some(k_bden)
}

pub(crate) fn bw_accumulate_shape(arity: &Arity, base: usize) -> Option<BwAccumulate<'_>> {
    let mut sites: Vec<&DirectCall> = Vec::new();
    let mut plus_vars: Vec<Var> = Vec::new();
    let (k_pi, ac2_init, lbody) = bw_acc_head(arity, base, &mut sites, &mut plus_vars)?;
    let abody = bw_acc_a_outer(ac2_init, base, &mut sites)?;
    let (k_aden, inner) = bw_acc_a_mid(abody, base, &mut sites, &mut plus_vars)?;
    let k_anum = bw_acc_a_inner(inner, base, &mut sites, &mut plus_vars)?;
    let bbody = bw_acc_b_outer(lbody, base, &mut sites)?;
    let (k_bnum, who) = bw_acc_b_mid(bbody, base, &mut sites, &mut plus_vars)?;
    let k_bden = bw_acc_b_den(who, base, &mut sites, &mut plus_vars)?;
    Some(BwAccumulate {
        keys: [
            k_pi.clone(),
            k_aden.clone(),
            k_anum.clone(),
            k_bden.clone(),
            k_bnum.clone(),
        ],
        plus_vars,
        sites,
    })
}

/// A native accumulate run: acc keys, plus vars, and the
/// ordinary body for exotic inputs.
pub(crate) struct BwAccCtx {
    pub(crate) keys: [Value; 5],
    pub(crate) body: KernBody,
}

/// Read a double (any other number stays ordinary: ints keep
/// Clojure's contagion — an untouched or int-only cell stays a
/// long, a quotient a ratio).
fn bw_num(v: &Value) -> Option<f64> {
    match v {
        Value::Double(x) => Some(*x),
        _ => None,
    }
}

/// Read a vector of doubles into a flat buffer.
fn bw_row(v: &Value) -> Option<Vec<f64>> {
    let Value::Vector(vec) = v else {
        return None;
    };
    vec.iter().map(|x| bw_num(&x)).collect()
}

/// Run the ordinary body over exotic inputs in a synthesized
/// frame (params only, like the top call).
fn bw_body_fallback(
    ev: &mut Evaluator,
    ctx: &BwAccCtx,
    ac: &Value,
    s: &Value,
    obs: &Value,
    gam: &Value,
    xi: &Value,
) -> Result<Value, Signal> {
    ctx.body.run(
        ev,
        &[ac.clone(), s.clone(), obs.clone(), gam.clone(), xi.clone()],
    )
}

/// Read a matrix (vector of double rows) into nested buffers.
fn bw_matrix(v: &Value) -> Option<Vec<Vec<f64>>> {
    let Value::Vector(outer) = v else {
        return None;
    };
    outer.iter().map(|row| bw_row(&row)).collect()
}

/// One native accumulate: validated buffers, direct writes,
/// and an ordinary-shaped acc map back.
/// `bw_accumulate_run` accumulator rows: `(pi, aden, anum,
/// bden, bnum)` buffers (`None` declines to ordinary).
#[allow(clippy::type_complexity)]
fn bw_acc_rows(
    acm: &Map,
    keys: &[Value; 5],
    s: usize,
    obs_idx: &[usize],
) -> Option<(Vec<f64>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>)> {
    let get = |k: &Value| acm.get(k).cloned();
    let (Some(pi0), Some(aden0), Some(anum0), Some(bden0), Some(bnum0)) = (
        get(&keys[0]),
        get(&keys[1]),
        get(&keys[2]),
        get(&keys[3]),
        get(&keys[4]),
    ) else {
        return None;
    };
    let (Some(pi), Some(aden), Some(bden)) = (bw_row(&pi0), bw_row(&aden0), bw_row(&bden0)) else {
        return None;
    };
    if aden.len() < s || bden.len() < s {
        return None;
    }
    let anum = bw_matrix(&anum0)?;
    let bnum = bw_matrix(&bnum0)?;
    if anum.len() < s || bnum.len() < s {
        return None;
    }
    if anum.iter().any(|r| r.len() < s) {
        return None;
    }
    if bnum
        .iter()
        .any(|r| r.len() <= obs_idx.iter().copied().max().unwrap_or(0))
    {
        return None;
    }
    Some((pi, aden, anum, bden, bnum))
}

/// `bw_accumulate_run` xi slices as matrices (`None` declines to
/// ordinary).
fn bw_acc_xi(xi_v: &Vector, t: usize, s: usize) -> Option<Vec<Vec<Vec<f64>>>> {
    if t >= 2 && xi_v.len() < t - 1 {
        return None;
    }
    let mut xi_m: Vec<Vec<Vec<f64>>> = Vec::with_capacity(xi_v.len());
    for tt in xi_v.iter() {
        let m = bw_matrix(&tt)?;
        if m.len() < s || m.iter().any(|r| r.len() < s) {
            return None;
        }
        xi_m.push(m);
    }
    Some(xi_m)
}

/// `bw_accumulate_run` phases: pi (mapv-2 shortest), a (triple
/// loop), b (double loop).
#[allow(clippy::too_many_arguments)]
fn bw_acc_phases(
    pi: &mut Vec<f64>,
    aden: &mut [f64],
    anum: &mut [Vec<f64>],
    bden: &mut [f64],
    bnum: &mut [Vec<f64>],
    gam_m: &[Vec<f64>],
    xi_m: &[Vec<Vec<f64>>],
    obs_idx: &[usize],
    s: usize,
    t: usize,
) {
    // pi phase (mapv-2 shortest).
    let n = pi.len().min(gam_m.first().map_or(0, Vec::len));
    pi.truncate(n);
    for (i, p) in pi.iter_mut().enumerate() {
        *p += gam_m[0][i];
    }
    // a phase (triple loop).
    for tt in 0..t.saturating_sub(1) {
        for i in 0..s {
            aden[i] += gam_m[tt][i];
            for j in 0..s {
                anum[i][j] += xi_m[tt][i][j];
            }
        }
    }
    // b phase (double loop).
    for tt in 0..t {
        let o = obs_idx[tt];
        for j in 0..s {
            let g = gam_m[tt][j];
            bden[j] += g;
            bnum[j][o] += g;
        }
    }
}

/// `bw_accumulate_run` rebuild: the map with the five keys
/// replaced (every other entry kept; assoc3 carries full maplike
/// semantics).
#[allow(clippy::too_many_arguments)]
fn bw_acc_rebuild(
    ev: &mut Evaluator,
    ctx: &BwAccCtx,
    acm: &Map,
    pi: Vec<f64>,
    aden: Vec<f64>,
    anum: Vec<Vec<f64>>,
    bden: Vec<f64>,
    bnum: Vec<Vec<f64>>,
) -> Result<Value, Signal> {
    let pi_v = Value::Vector(Vector::from_vec(
        pi.into_iter().map(Value::Double).collect(),
    ));
    let aden_v = Value::Vector(Vector::from_vec(
        aden.into_iter().map(Value::Double).collect(),
    ));
    let bden_v = Value::Vector(Vector::from_vec(
        bden.into_iter().map(Value::Double).collect(),
    ));
    let anum_v = Value::Vector(Vector::from_vec(
        anum.into_iter()
            .map(|r| Value::Vector(Vector::from_vec(r.into_iter().map(Value::Double).collect())))
            .collect(),
    ));
    let bnum_v = Value::Vector(Vector::from_vec(
        bnum.into_iter()
            .map(|r| Value::Vector(Vector::from_vec(r.into_iter().map(Value::Double).collect())))
            .collect(),
    ));
    let mut out = Value::Map(acm.clone());
    for (k, v) in [
        (&ctx.keys[0], pi_v),
        (&ctx.keys[1], aden_v),
        (&ctx.keys[2], anum_v),
        (&ctx.keys[3], bden_v),
        (&ctx.keys[4], bnum_v),
    ] {
        out = crate::coll::assoc3(ev, out, k, v).map_err(|e| ev.throw(e))?;
    }
    Ok(out)
}

pub(crate) fn bw_accumulate_run(
    ev: &mut Evaluator,
    ctx: &BwAccCtx,
    ac: &Value,
    s: &Value,
    obs: &Value,
    gam: &Value,
    xi: &Value,
) -> Result<Value, Signal> {
    #[cfg(test)]
    BWACC_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    macro_rules! ordinary {
        () => {
            bw_body_fallback(ev, ctx, ac, s, obs, gam, xi)
        };
    }
    let Value::Int(s) = s else {
        return ordinary!();
    };
    let Ok(s) = usize::try_from(*s) else {
        return ordinary!();
    };
    let Value::Vector(obsv) = obs else {
        return ordinary!();
    };
    let t = obsv.len();
    let Some(obs_idx) = bw_obs_idx(obsv) else {
        return ordinary!();
    };
    let Value::Map(acm) = ac else {
        return ordinary!();
    };
    let Some((mut pi, mut aden, mut anum, mut bden, mut bnum)) =
        bw_acc_rows(acm, &ctx.keys, s, &obs_idx)
    else {
        return ordinary!();
    };
    let Some(gam_m) = bw_matrix(gam) else {
        return ordinary!();
    };
    if gam_m.len() < t.max(1) || gam_m.iter().any(|r| r.len() < s) {
        return ordinary!();
    }
    let Value::Vector(xi_v) = xi else {
        return ordinary!();
    };
    let Some(xi_m) = bw_acc_xi(xi_v, t, s) else {
        return ordinary!();
    };
    bw_acc_phases(
        &mut pi, &mut aden, &mut anum, &mut bden, &mut bnum, &gam_m, &xi_m, &obs_idx, s, t,
    );
    bw_acc_rebuild(ev, ctx, acm, pi, aden, anum, bden, bnum)
}

/// Match `(range e)` / `(range (dec e))` bounds.
fn bw_range<'e>(e: &'e Expr, sites: &mut Vec<&'e DirectCall>) -> Option<(usize, bool)> {
    let range = core_call(e, "range", 1)?;
    let [arg] = call_args::<1>(range)?;
    sites.push(range);
    if let Some(slot) = fill_local(arg) {
        return Some((slot, false));
    }
    if let Some(dec) = core_call(arg, "dec", 1) {
        let [inner] = call_args::<1>(dec)?;
        sites.push(dec);
        return Some((fill_local(inner)?, true));
    }
    if let Some(sub) = core_call(arg, "-", 2) {
        let [inner, one] = call_args::<2>(sub)?;
        if !matches!(one, Expr::Literal(Value::Int(1))) {
            return None;
        }
        sites.push(sub);
        return Some((fill_local(inner)?, true));
    }
    None
}

/// A matched xi-prod helper (see `bw_xiprod_shape`):
/// eight params, one nested product over matrix reads.
pub(crate) struct BwXiProd<'e> {
    sites: Vec<&'e DirectCall>,
}

/// Match `(* (* (* A B) C) D)` with A/B/C/D the four matrix
/// reads over `[al be a b obs tt i j]` (slots 0..8).
/// A `bw_xiprod_shape` spine: `(* (* (* A B) C) D)`.
/// Returns the operands.
fn bw_xiprod_spine<'e>(
    body: &'e Expr,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(&'e Expr, &'e Expr, &'e Expr, &'e Expr)> {
    let m3 = core_call(body, "*", 2)?;
    let [m2e, d] = call_args::<2>(m3)?;
    sites.push(m3);
    let m2 = core_call(m2e, "*", 2)?;
    let [m1e, c] = call_args::<2>(m2)?;
    sites.push(m2);
    let m1 = core_call(m1e, "*", 2)?;
    let [a, b] = call_args::<2>(m1)?;
    sites.push(m1);
    Some((a, b, c, d))
}

/// One `bw_xiprod_shape` double-nth: `(nth (nth m x) y)`.
fn bw_xiprod_nth2<'e>(
    e: &'e Expr,
    m: usize,
    x: usize,
    y: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<()> {
    let nth = core_call(e, "nth", 2)?;
    let [coll, jj] = call_args::<2>(nth)?;
    if fill_local(jj)? != y {
        return None;
    }
    let inner = core_call(coll, "nth", 2)?;
    let [mm, ii] = call_args::<2>(inner)?;
    if fill_local(mm)? != m || fill_local(ii)? != x {
        return None;
    }
    sites.push(nth);
    sites.push(inner);
    Some(())
}

/// `bw_xiprod_shape` C: `(nth (nth b j) (nth obs (inc tt)))`.
fn bw_xiprod_c<'e>(c: &'e Expr, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let couter = core_call(c, "nth", 2)?;
    let [coll, o_e] = call_args::<2>(couter)?;
    let inner = core_call(coll, "nth", 2)?;
    let [bb, jj] = call_args::<2>(inner)?;
    if fill_local(bb)? != 3 || fill_local(jj)? != 7 {
        return None;
    }
    let (nth, inc) = bw_obs_next(o_e)?;
    sites.push(couter);
    sites.push(nth);
    sites.push(inner);
    sites.push(inc);
    Some(())
}

/// Match `(nth obs (inc tt))` (`obs` at slot 4, `tt` at 5): the
/// `nth` and `inc` sites.
fn bw_obs_next(o_e: &Expr) -> Option<(&DirectCall, &DirectCall)> {
    let nth = core_call(o_e, "nth", 2)?;
    let [oo, inc_e] = call_args::<2>(nth)?;
    let inc = core_call(inc_e, "inc", 1)?;
    (fill_local(oo)? == 4 && fill_local(&inc.args[0])? == 5).then_some((nth, inc))
}

/// `bw_xiprod_shape` D: `(nth (nth be (inc tt)) j)`.
fn bw_xiprod_d<'e>(d: &'e Expr, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let nth = core_call(d, "nth", 2)?;
    let [coll, jj] = call_args::<2>(nth)?;
    if fill_local(jj)? != 7 {
        return None;
    }
    let inner = core_call(coll, "nth", 2)?;
    let [bb, inc_e] = call_args::<2>(inner)?;
    if fill_local(bb)? != 1 {
        return None;
    }
    let inc = core_call(inc_e, "inc", 1)?;
    if fill_local(&inc.args[0])? != 5 {
        return None;
    }
    sites.push(nth);
    sites.push(inner);
    sites.push(inc);
    Some(())
}

pub(crate) fn bw_xiprod_shape(arity: &Arity) -> Option<BwXiProd<'_>> {
    let body = kd_helper_body(arity)?;
    let mut sites: Vec<&DirectCall> = Vec::new();
    let (a, b, c, d) = bw_xiprod_spine(body, &mut sites)?;
    // A=(nth (nth al tt) i), B=(nth (nth a i) j).
    for (e, m, x, y) in [(a, 0, 5, 6), (b, 2, 6, 7)] {
        bw_xiprod_nth2(e, m, x, y, &mut sites)?;
    }
    bw_xiprod_c(c, &mut sites)?;
    bw_xiprod_d(d, &mut sites)?;
    Some(BwXiProd { sites })
}

/// A matched xis (see `bw_xis_shape`): five params, per-row
/// totals plus normalized matrices over xi-prod calls.
pub(crate) struct BwXis<'e> {
    pub(crate) xiprod_var: Var,
    plus_var: Var,
    sites: Vec<&'e DirectCall>,
}

/// Match `(range s)` over the `s` slot, recording the site.
fn bw_range_slot<'e>(r: &'e Expr, s_slot: usize, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let range = core_call(r, "range", 1)?;
    if fill_local(&range.args[0])? != s_slot {
        return None;
    }
    sites.push(range);
    Some(())
}

/// Match an 8-arg xi-prod call's slots: the five `xis` params,
/// `tt`, and the `i`/`j` nest slots.
fn bw_prod_slots(
    args: &[Expr],
    base: usize,
    tt: usize,
    i_slot: usize,
    j_slot: usize,
) -> Option<()> {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = args else {
        return None;
    };
    let slots: Vec<Option<usize>> = [a0, a1, a2, a3, a4, a5, a6, a7]
        .iter()
        .map(|a| fill_local(a))
        .collect();
    let expected = [
        Some(base),
        Some(base + 1),
        Some(base + 2),
        Some(base + 3),
        Some(base + 4),
        Some(tt),
        Some(i_slot),
        Some(j_slot),
    ];
    if slots.as_slice() != expected.as_slice() {
        return None;
    }
    Some(())
}

/// Match `(reduce + (for [i (range s) j (range s)] (prod al
/// be a b obs tt i j)))`: the total over one xi-prod var.
fn bw_xis_total<'e>(
    e: &'e Expr,
    base: usize,
    tt: usize,
    s_slot: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(Var, Var)> {
    let red = core_call(e, "reduce", 2)?;
    let [plus_e, for_e] = call_args::<2>(red)?;
    let Expr::Global(p) = plus_e else {
        return None;
    };
    if p.sym.namespace() != Some("clojure.core") || p.sym.name() != "+" {
        return None;
    }
    let plus_var = p.clone();
    sites.push(red);
    let mapcat = core_call(for_e, "mapcat", 2)?;
    let [ofn_e, r1] = call_args::<2>(mapcat)?;
    sites.push(mapcat);
    bw_range_slot(r1, s_slot, sites)?;
    let obody = fn1_body(ofn_e)?;
    let map = core_call(obody, "map", 2)?;
    let [ifn_e, r2] = call_args::<2>(map)?;
    sites.push(map);
    bw_range_slot(r2, s_slot, sites)?;
    let ibody = fn1_body(ifn_e)?;
    // `i`/`j` nest in the fors (`tot` unbound in its own
    // init: visible base+8/+9).
    let Expr::Invoke { head, args, .. } = ibody else {
        return None;
    };
    let Expr::Global(v) = head.as_ref() else {
        return None;
    };
    bw_prod_slots(args.as_slice(), base, tt, base + 8, base + 9)?;
    Some((v.clone(), plus_var))
}

/// Match `(mapv (fn [i] (mapv (fn [j] (/ (prod ...) tot))
/// (range s))) (range s))`: the normalized matrix.
fn bw_xis_mat<'e>(
    e: &'e Expr,
    base: usize,
    tt: usize,
    tot: usize,
    s_slot: usize,
    prod_id: u64,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<()> {
    let mapv = core_call(e, "mapv", 2)?;
    let [ifn_e, r1] = call_args::<2>(mapv)?;
    sites.push(mapv);
    bw_range_slot(r1, s_slot, sites)?;
    let ibody = fn1_body(ifn_e)?;
    let mapv = core_call(ibody, "mapv", 2)?;
    let [jfn_e, r2] = call_args::<2>(mapv)?;
    sites.push(mapv);
    bw_range_slot(r2, s_slot, sites)?;
    let jbody = fn1_body(jfn_e)?;
    let div = core_call(jbody, "/", 2)?;
    let [prod_e, tot_e] = call_args::<2>(div)?;
    sites.push(div);
    if fill_local(tot_e)? != tot {
        return None;
    }
    let Expr::Invoke { head, args, .. } = prod_e else {
        return None;
    };
    let Expr::Global(v) = head.as_ref() else {
        return None;
    };
    if v.id != prod_id {
        return None;
    }
    bw_prod_slots(args.as_slice(), base, tt, base + 9, base + 10)
}

/// Match `(let [s (count a) t (count obs)] (mapv (fn [tt]
/// Match `(count v)` over the `slot` local, recording the site.
fn bw_count_slot<'e>(init: &'e Expr, slot: usize, sites: &mut Vec<&'e DirectCall>) -> Option<()> {
    let count = core_call(init, "count", 1)?;
    if fill_local(&count.args[0])? != slot {
        return None;
    }
    sites.push(count);
    Some(())
}

/// (let [tot TOTAL] MAT)) (range (dec t))))`.
pub(crate) fn bw_xis_shape(arity: &Arity, base: usize) -> Option<BwXis<'_>> {
    if arity.rest.is_some() {
        return None;
    }
    if arity.fixed.len() != 5 || !arity.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::Let { bindings, body } = body else {
        return None;
    };
    let [(Pattern::Symbol(_), s_init), (Pattern::Symbol(_), t_init)] = bindings.as_slice() else {
        return None;
    };
    let mut sites: Vec<&DirectCall> = Vec::new();
    bw_count_slot(s_init, base + 2, &mut sites)?;
    bw_count_slot(t_init, base + 4, &mut sites)?;
    let [b] = body.as_slice() else {
        return None;
    };
    let mapv = core_call(b, "mapv", 2)?;
    let [tfn_e, trange] = call_args::<2>(mapv)?;
    sites.push(mapv);
    let (tslot, dec) = bw_range(trange, &mut sites)?;
    if tslot != base + 6 || !dec {
        return None;
    }
    let tbody = fn1_body(tfn_e)?;
    let Expr::Let { bindings, body } = tbody else {
        return None;
    };
    let [(Pattern::Symbol(_), tot_init)] = bindings.as_slice() else {
        return None;
    };
    let [mat_e] = body.as_slice() else {
        return None;
    };
    let (prod_var, plus_var) = bw_xis_total(tot_init, base, base + 7, base + 5, &mut sites)?;
    bw_xis_mat(
        mat_e,
        base,
        base + 7,
        base + 8,
        base + 5,
        prod_var.id,
        &mut sites,
    )?;
    Some(BwXis {
        xiprod_var: prod_var,
        plus_var,
        sites,
    })
}

/// A native xis run: the ordinary body for exotic inputs.
pub(crate) struct BwXisCtx {
    pub(crate) body: KernBody,
}

/// Runtime-matched xi-prod state: identity baseline plus the
/// helper's baked op sites.
struct BwXisHelpers {
    code: Option<Arc<[Arity]>>,
    sites: Vec<crate::vm_ops::Site>,
}

/// Resolve and shape-match xi-prod (cached by code identity).
fn bw_xis_helper(ev: &mut Evaluator, cache: &Mutex<BwXisHelpers>, xiprod_var: &Var) -> Option<()> {
    let root = ev.deref_var_cached(xiprod_var.id, &xiprod_var.sym);
    let code = crate::ext::as_closure(&root).map(|c| Arc::clone(&c.arities));
    let mut h = cache.lock().unwrap_or_else(|e| e.into_inner());
    let hit = match (&h.code, &code) {
        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
        _ => false,
    };
    if !hit {
        let psites = bw_xiprod_shape(kd_find_arity(&code, 8)?)?;
        h.code = code.clone();
        h.sites = psites
            .sites
            .iter()
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
    }
    if !sites_ok(&h.sites, ev) {
        return None;
    }
    Some(())
}

/// One native xis: validated matrices, per-row totals plus
/// normalized matrices, ordinary-shaped vectors back.
/// One `bw_xis_run` observation row as indices.
fn bw_obs_idx(obs_v: &Vector) -> Option<Vec<usize>> {
    let mut obs_idx: Vec<usize> = Vec::with_capacity(obs_v.len());
    for o in obs_v.iter() {
        let Value::Int(i) = o else {
            return None;
        };
        let Ok(j) = usize::try_from(i) else {
            return None;
        };
        obs_idx.push(j);
    }
    Some(obs_idx)
}

/// One `bw_xis_run` `tt` slice: the total (folded from the first,
/// in row-major for order) plus the normalized matrix over the
/// xi-prod calls.
#[allow(clippy::too_many_arguments)]
fn bw_xis_slice(
    al_m: &[Vec<f64>],
    a_m: &[Vec<f64>],
    b_m: &[Vec<f64>],
    be_m: &[Vec<f64>],
    obs_idx: &[usize],
    s: usize,
    tt: usize,
) -> Value {
    let mut tot: Option<f64> = None;
    for i in 0..s {
        for j in 0..s {
            let p = bw_prod(al_m, a_m, b_m, be_m, obs_idx, tt, i, j);
            tot = Some(tot.map_or(p, |t| t + p));
        }
    }
    let mut mat: Vec<Value> = Vec::with_capacity(s);
    for i in 0..s {
        let mut row: Vec<Value> = Vec::with_capacity(s);
        for j in 0..s {
            let p = bw_prod(al_m, a_m, b_m, be_m, obs_idx, tt, i, j);
            row.push(Value::Double(p / tot.unwrap_or(0.0)));
        }
        mat.push(Value::Vector(Vector::from_vec(row)));
    }
    Value::Vector(Vector::from_vec(mat))
}

pub(crate) fn bw_xis_run(
    ev: &mut Evaluator,
    ctx: &BwXisCtx,
    al: &Value,
    be: &Value,
    a: &Value,
    b: &Value,
    obs: &Value,
) -> Result<Value, Signal> {
    #[cfg(test)]
    BWXIS_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    macro_rules! ordinary {
        () => {
            bw_xis_fallback(ev, ctx, al, be, a, b, obs)
        };
    }
    let Value::Vector(a_v) = a else {
        return ordinary!();
    };
    let s = a_v.len();
    let Value::Vector(obs_v) = obs else {
        return ordinary!();
    };
    let t = obs_v.len();
    let Some(obs_idx) = bw_obs_idx(obs_v) else {
        return ordinary!();
    };
    let Some(a_m) = bw_matrix(a) else {
        return ordinary!();
    };
    if a_m.iter().any(|r| r.len() < s) {
        return ordinary!();
    }
    let Some(b_m) = bw_matrix(b) else {
        return ordinary!();
    };
    if b_m.len() != s {
        return ordinary!();
    }
    if b_m
        .iter()
        .any(|r| r.len() <= obs_idx.iter().copied().max().unwrap_or(0))
    {
        return ordinary!();
    }
    let Some(al_m) = bw_matrix(al) else {
        return ordinary!();
    };
    let Some(be_m) = bw_matrix(be) else {
        return ordinary!();
    };
    if al_m.len() < t || be_m.len() < t {
        return ordinary!();
    }
    if al_m.iter().chain(be_m.iter()).any(|r| r.len() < s) {
        return ordinary!();
    }
    let mut out: Vec<Value> = Vec::with_capacity(t.saturating_sub(1));
    for tt in 0..t.saturating_sub(1) {
        out.push(bw_xis_slice(&al_m, &a_m, &b_m, &be_m, &obs_idx, s, tt));
    }
    Ok(Value::Vector(Vector::from_vec(out)))
}

/// `(* (* (* A B) C) D)` in source nesting order over flat
/// buffers (identical bits to the ordinary nesting).
#[allow(clippy::too_many_arguments)]
fn bw_prod(
    al: &[Vec<f64>],
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    be: &[Vec<f64>],
    obs: &[usize],
    tt: usize,
    i: usize,
    j: usize,
) -> f64 {
    let m1 = al[tt][i] * a[i][j];
    let m2 = m1 * b[j][obs[tt + 1]];
    m2 * be[tt + 1][j]
}

/// Run the ordinary body over exotic inputs in a synthesized
/// frame (params only, like the top call).
fn bw_xis_fallback(
    ev: &mut Evaluator,
    ctx: &BwXisCtx,
    al: &Value,
    be: &Value,
    a: &Value,
    b: &Value,
    obs: &Value,
) -> Result<Value, Signal> {
    ctx.body.run(
        ev,
        &[al.clone(), be.clone(), a.clone(), b.clone(), obs.clone()],
    )
}

/// A matched report helper's field keywords.
#[derive(Clone)]
pub(crate) struct KdRepKws {
    pub(crate) leaf: clj_value::Keyword,
    pub(crate) pt: clj_value::Keyword,
    pub(crate) left: clj_value::Keyword,
    pub(crate) right: clj_value::Keyword,
}

/// Runtime-matched helper state: identity baselines, the report
/// keywords, and the helpers' baked op sites.
struct KdHelpers {
    disj: Option<Arc<[Arity]>>,
    ins: Option<Arc<[Arity]>>,
    rep: Option<Arc<[Arity]>>,
    rep_kws: Option<KdRepKws>,
    sites: Vec<crate::vm_ops::Site>,
}

/// Resolve and shape-match the three helpers (cached by code
/// identity): the report root and keywords on success. A site
/// miss, a lock miss, or an unmatched helper declines.
/// Refill the `kd_helpers` cache: shape-match the disjoint,
/// inside, and report helpers and their op sites.
fn kd_helpers_refill(
    h: &mut KdHelpers,
    dcode: &Option<Arc<[Arity]>>,
    icode: &Option<Arc<[Arity]>>,
    rcode: &Option<Arc<[Arity]>>,
    rep_id: u64,
) -> Option<()> {
    let dsites = kd_disj_shape(kd_find_arity(dcode, 4)?)?;
    let isites = kd_ins_shape(kd_find_arity(icode, 4)?)?;
    let (rep_kws, rsites) = kd_rep_shape(kd_find_arity(rcode, 1)?, rep_id)?;
    h.disj = dcode.clone();
    h.ins = icode.clone();
    h.rep = rcode.clone();
    h.rep_kws = Some(rep_kws);
    h.sites = dsites
        .iter()
        .chain(isites.iter())
        .chain(rsites.iter())
        .map(|c| crate::vm_ops::Site::new(site_of(c)))
        .collect();
    Some(())
}

fn kd_helpers(
    ev: &mut Evaluator,
    cache: &Mutex<KdHelpers>,
    disj_var: &Var,
    ins_var: &Var,
    rep_var: &Var,
) -> Option<(Value, KdRepKws)> {
    let droot = ev.deref_var_cached(disj_var.id, &disj_var.sym);
    let iroot = ev.deref_var_cached(ins_var.id, &ins_var.sym);
    let rroot = ev.deref_var_cached(rep_var.id, &rep_var.sym);
    let dcode = crate::ext::as_closure(&droot).map(|c| Arc::clone(&c.arities));
    let icode = crate::ext::as_closure(&iroot).map(|c| Arc::clone(&c.arities));
    let rcode = crate::ext::as_closure(&rroot).map(|c| Arc::clone(&c.arities));
    let mut h = cache.lock().unwrap_or_else(|e| e.into_inner());
    let hit = same_code_tables(&h.disj, &dcode)
        && same_code_tables(&h.ins, &icode)
        && same_code_tables(&h.rep, &rcode);
    if !hit {
        kd_helpers_refill(&mut h, &dcode, &icode, &rcode, rep_var.id)?;
    }
    if !sites_ok(&h.sites, ev) {
        return None;
    }
    Some((rroot, h.rep_kws.clone()?))
}

/// Match `(if (:leaf n) [(:pt n)] (vec (concat (rep (:left
/// n)) (rep (:right n)))))`: field keywords plus op sites.
fn kd_rep_shape(arity: &Arity, rep_id: u64) -> Option<(KdRepKws, Vec<&DirectCall>)> {
    let body = kd_helper_body(arity)?;
    let Expr::If { test, then, els } = body else {
        return None;
    };
    let leaf = kd_field(test, 0)?;
    let Expr::VecLit(items, None) = then.as_ref() else {
        return None;
    };
    let [one] = items.as_slice() else {
        return None;
    };
    let pt = kd_field(one, 0)?;
    let mut sites: Vec<&DirectCall> = Vec::new();
    let vec = core_call(els, "vec", 1)?;
    let [arg] = call_args::<1>(vec)?;
    let concat = core_call(arg, "concat", 2)?;
    let [l, r] = call_args::<2>(concat)?;
    sites.push(vec);
    sites.push(concat);
    let mut kws: Vec<clj_value::Keyword> = Vec::new();
    for call in [l, r] {
        let Expr::Invoke { head, args, .. } = call else {
            return None;
        };
        let Expr::Global(v) = head.as_ref() else {
            return None;
        };
        if v.id != rep_id {
            return None;
        }
        let [kid] = args.as_slice() else {
            return None;
        };
        kws.push(kd_field(kid, 0)?);
    }
    let [left, right] = kws.try_into().ok()?;
    Some((
        KdRepKws {
            leaf,
            pt,
            left,
            right,
        },
        sites,
    ))
}

/// One native arm child: the child field plus bound updates
/// (`true` = `(inc s2)`).
#[derive(Clone)]
pub(crate) struct KdArmRt {
    pub(crate) kid: Value,
    pub(crate) updates: KdUpdates,
}

/// A native arm's bound updates, inline for the usual one or two.
pub(crate) type KdUpdates = SmallVec<[(usize, bool); 4]>;

/// The native report helper: field keywords plus the ordinary
/// root for exotic nodes.
pub(crate) struct KdRepRt {
    pub(crate) leaf: Value,
    pub(crate) pt: Value,
    pub(crate) left: Value,
    pub(crate) right: Value,
    pub(crate) root: Value,
}

/// A native kd-visit run: query bounds, field keywords, arms,
/// the report helper, and the ordinary body for exotic nodes.
pub(crate) struct KdCtx {
    pub(crate) q: [i64; 4],
    pub(crate) leaf: Value,
    pub(crate) pt: Value,
    pub(crate) split: Value,
    pub(crate) axis: Value,
    pub(crate) arms: [[KdArmRt; 2]; 2],
    pub(crate) rep: KdRepRt,
    pub(crate) body: KernBody,
}

/// `(or (and (some? hi) (< hi rl)) (and (some? lo) (> lo
/// rh)))` over int-or-open bounds.
fn kd_disjoint(lo: Option<i64>, hi: Option<i64>, rl: i64, rh: i64) -> bool {
    hi.is_some_and(|h| h < rl) || lo.is_some_and(|l| l > rh)
}

/// `(and (some? lo) (some? hi) (>= lo rl) (<= hi rh))` over
/// int-or-open bounds.
fn kd_inside(lo: Option<i64>, hi: Option<i64>, rl: i64, rh: i64) -> bool {
    matches!((lo, hi), (Some(l), Some(h)) if l >= rl && h <= rh)
}

/// Run the ordinary body over one exotic node in a synthesized
/// frame (params only, like the top call) and splice its
/// realized vector into the output.
fn kd_body_fallback(
    ev: &mut Evaluator,
    ctx: &KdCtx,
    node: &Value,
    b: [Option<i64>; 4],
    out: &mut Vec<Value>,
) -> Result<(), Signal> {
    let mut params: SmallVec<[Value; 9]> = SmallVec::new();
    params.push(node.clone());
    params.extend(ctx.q.iter().map(|q| Value::Int(*q)));
    params.extend(b.iter().map(|bound| bound.map_or(Value::Nil, Value::Int)));
    let result = ctx.body.run(ev, &params)?;
    let Value::Vector(v) = result else {
        unreachable!("kd body vector");
    };
    out.extend(v.iter());
    Ok(())
}

/// Unpack `try_kd_exec` regs: the node plus four `Int` query
/// bounds and four `Int`-or-`nil` box bounds.
pub(crate) fn kd_exec_regs(regs: &[Value]) -> Option<(Value, [i64; 4], [Option<i64>; 4])> {
    let node = regs[0].clone();
    let mut q = [0i64; 4];
    for (i, slot) in q.iter_mut().enumerate() {
        let Value::Int(v) = regs[1 + i].clone() else {
            return None;
        };
        *slot = v;
    }
    let mut b = [None; 4];
    for (i, slot) in b.iter_mut().enumerate() {
        match regs[5 + i].clone() {
            Value::Int(v) => *slot = Some(v),
            Value::Nil => {}
            _ => return None,
        }
    }
    Some((node, q, b))
}

/// One native visit level (guarded, like an ordinary call):
/// prune, report, or descend, falling back per exotic node.
pub(crate) fn kd_visit(
    ev: &mut Evaluator,
    ctx: &KdCtx,
    node: &Value,
    b: [Option<i64>; 4],
    out: &mut Vec<Value>,
) -> Result<(), Signal> {
    #[cfg(test)]
    KD_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ev.guarded_call(|ev| kd_visit_inner(ev, ctx, node, b, out).map(|()| Value::Nil))
        .map(|_| ())
}

fn kd_visit_inner(
    ev: &mut Evaluator,
    ctx: &KdCtx,
    node: &Value,
    b: [Option<i64>; 4],
    out: &mut Vec<Value>,
) -> Result<(), Signal> {
    if kd_disjoint(b[0], b[1], ctx.q[0], ctx.q[1]) || kd_disjoint(b[2], b[3], ctx.q[2], ctx.q[3]) {
        return Ok(());
    }
    if kd_inside(b[0], b[1], ctx.q[0], ctx.q[1]) && kd_inside(b[2], b[3], ctx.q[2], ctx.q[3]) {
        return kd_report(ev, ctx, node, out);
    }
    let Value::Map(_) = node else {
        return kd_body_fallback(ev, ctx, node, b, out);
    };
    let Some(leaf) = crate::vm_intrinsics::get_of(node, &ctx.leaf, None) else {
        return kd_body_fallback(ev, ctx, node, b, out);
    };
    if matches!(leaf, Value::Nil | Value::Bool(false)) {
        return kd_visit_split(ev, ctx, node, b, out);
    }
    // The leaf read proved an unsorted map, so this lookup always
    // answers; a missing or exotic point still falls back.
    let ptv = match crate::vm_intrinsics::get_of(node, &ctx.pt, None) {
        Some(Value::Vector(ptv)) => ptv,
        _ => return kd_body_fallback(ev, ctx, node, b, out),
    };
    let (Some(x), Some(y)) = (ptv.get_int(0), ptv.get_int(1)) else {
        return kd_body_fallback(ev, ctx, node, b, out);
    };
    let (Some(x2), Some(y2)) = (x.checked_mul(2), y.checked_mul(2)) else {
        return kd_body_fallback(ev, ctx, node, b, out);
    };
    if ctx.q[0] <= x2 && x2 <= ctx.q[1] && ctx.q[2] <= y2 && y2 <= ctx.q[3] {
        out.push(Value::Vector(Vector::from_vec(vec![
            Value::Int(x),
            Value::Int(y),
        ])));
    }
    Ok(())
}

/// The split descent: read the split/axis, pick the arm, and
/// visit each child with its updated bounds.
fn kd_visit_split(
    ev: &mut Evaluator,
    ctx: &KdCtx,
    node: &Value,
    b: [Option<i64>; 4],
    out: &mut Vec<Value>,
) -> Result<(), Signal> {
    // The leaf read proved an unsorted map, so both lookups always
    // answer; missing or exotic coordinates still fall back.
    let (Some(Value::Int(split)), Some(Value::Int(axis))) = (
        crate::vm_intrinsics::get_of(node, &ctx.split, None),
        crate::vm_intrinsics::get_of(node, &ctx.axis, None),
    ) else {
        return kd_body_fallback(ev, ctx, node, b, out);
    };
    let Some(s2) = split.checked_mul(2) else {
        return kd_body_fallback(ev, ctx, node, b, out);
    };
    let arm = if axis == 0 { 0 } else { 1 };
    for kid in &ctx.arms[arm] {
        // The coordinate reads proved an unsorted map, so this
        // lookup always answers (a missing child reads nil).
        let kid_node =
            crate::vm_intrinsics::get_of(node, &kid.kid, None).expect("kd unsorted child lookup");
        let mut nb = b;
        // `s2` is even and below max (its double never overflowed),
        // so `inc` never overflows either.
        debug_assert!(s2 < i64::MAX);
        for (pos, inc) in &kid.updates {
            nb[*pos] = Some(if *inc { s2 + 1 } else { s2 });
        }
        kd_visit(ev, ctx, &kid_node, nb, out)?;
    }
    Ok(())
}

/// The native report: push every `:pt` below a map node (guarded
/// per level); exotic nodes run the ordinary report root.
fn kd_report(
    ev: &mut Evaluator,
    ctx: &KdCtx,
    node: &Value,
    out: &mut Vec<Value>,
) -> Result<(), Signal> {
    ev.guarded_call(|ev| kd_report_inner(ev, ctx, node, out).map(|()| Value::Nil))
        .map(|_| ())
}

/// An exotic report node runs the ordinary report root and
/// splices its realized vector into the output.
fn kd_report_exotic(
    ev: &mut Evaluator,
    ctx: &KdCtx,
    node: &Value,
    out: &mut Vec<Value>,
) -> Result<(), Signal> {
    let result = ev.call(&ctx.rep.root, std::slice::from_ref(node))?;
    let Value::Vector(v) = result else {
        unreachable!("kd report vector");
    };
    out.extend(v.iter());
    Ok(())
}

fn kd_report_inner(
    ev: &mut Evaluator,
    ctx: &KdCtx,
    node: &Value,
    out: &mut Vec<Value>,
) -> Result<(), Signal> {
    let Value::Map(_) = node else {
        return kd_report_exotic(ev, ctx, node, out);
    };
    let Some(leaf) = crate::vm_intrinsics::get_of(node, &ctx.rep.leaf, None) else {
        return kd_report_exotic(ev, ctx, node, out);
    };
    // The leaf read proved an unsorted map, so these lookups
    // always answer (missing fields read nil).
    if !matches!(leaf, Value::Nil | Value::Bool(false)) {
        let pt = crate::vm_intrinsics::get_of(node, &ctx.rep.pt, None)
            .expect("kd unsorted report point");
        out.push(pt);
        return Ok(());
    }
    for kid in [&ctx.rep.left, &ctx.rep.right] {
        let kid_node =
            crate::vm_intrinsics::get_of(node, kid, None).expect("kd unsorted report child");
        kd_report(ev, ctx, &kid_node, out)?;
    }
    Ok(())
}

/// A matched backtracking search (see `nq_backtrack_shape`):
/// params `[n r cur s1 s2 s3]`, a base over `cur` alone, and an
/// `or` of membership guards feeding same-shaped conjuncts.
pub(crate) struct NqShape<'e> {
    pub(crate) self_var: Var,
    pub(crate) base: &'e Expr,
    pub(crate) guards: Vec<(usize, QueenKey)>,
    pub(crate) conj: [QueenKey; 3],
    pub(crate) hit_prunes: bool,
    pub(crate) sites: Vec<&'e DirectCall>,
}

/// Match `(if (= r n) base (mapcat (fn [c] (if (or (contains?
/// s k) ...) [] (self n (inc r) (conj cur c) ...))) (range n)))`
/// over six symbol params (anything else declines).
pub(crate) fn nq_backtrack_shape(arity: &Arity, base: usize) -> Option<NqShape<'_>> {
    if arity.rest.is_some() {
        return None;
    }
    if arity.fixed.len() != 6 || !arity.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = body else {
        return None;
    };
    let Expr::DirectNative(eq) = test.as_ref() else {
        return None;
    };
    if crate::vm_ops::core_name(eq) != Some("=") {
        return None;
    }
    match eq.args.as_slice() {
        [Expr::Local(a), Expr::Local(b)]
            if (*a == base + 1 && *b == base) || (*a == base && *b == base + 1) => {}
        _ => return None,
    }
    let mut sites: Vec<&DirectCall> = vec![eq];
    // The `else` branch steps the search; the `then` branch is the
    // base (a step in `then` fans one level instead of searching,
    // so it stays ordinary). A clean base reads `cur` alone, which
    // a step shape (reading `n`, `r`, and the sets) never does.
    let step = nq_step_shape(els.as_ref(), base)?;
    let base_e = then.as_ref();
    if !nq_base_clean(base_e, base) {
        return None;
    }
    sites.extend(step.sites);
    Some(NqShape {
        self_var: step.var,
        base: base_e,
        guards: step.guards,
        conj: step.conj,
        hit_prunes: step.hit_prunes,
        sites,
    })
}

/// A matched search step: the self var, guards over set indices
/// 0..3, the three conjoined keys the driver places (one per set,
/// in set order), the prune sense, and the call sites bypassed.
struct NqStep<'e> {
    var: Var,
    guards: Vec<(usize, QueenKey)>,
    conj: [QueenKey; 3],
    hit_prunes: bool,
    sites: Vec<&'e DirectCall>,
}

/// Match `(mapcat (fn [c] (if guard [] (self ...))) (range n))`.
/// An `nq_step_shape` head: `(mapcat (fn [c] body)
/// (range n))`. Returns the calls and the unwrapped body.
fn nq_step_head(e: &Expr, base: usize) -> Option<(&DirectCall, &DirectCall, &Expr)> {
    let Expr::DirectNative(mapcat) = e else {
        return None;
    };
    if crate::vm_ops::core_name(mapcat) != Some("mapcat") {
        return None;
    }
    let [fun, range] = mapcat.args.as_slice() else {
        return None;
    };
    let Expr::DirectNative(range) = range else {
        return None;
    };
    if crate::vm_ops::core_name(range) != Some("range") {
        return None;
    };
    let [Expr::Local(rr)] = range.args.as_slice() else {
        return None;
    };
    if *rr != base {
        return None;
    }
    let fbody = fn1_body(fun)?;
    let fbody = match fbody {
        Expr::Do(inner) => match inner.as_slice() {
            [one] => one,
            _ => return None,
        },
        other => other,
    };
    Some((mapcat, range, fbody))
}

/// `nq_step_shape` guards: the unrolled `or` (or lone guard) of
/// `(contains? set key)` over the sets.
fn nq_step_guards<'e>(
    test: &'e Expr,
    r: usize,
    c: usize,
    base: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<Vec<(usize, QueenKey)>> {
    let mut arms: Vec<&Expr> = Vec::new();
    let mut cur = test;
    loop {
        match fill_or_shape(cur) {
            Some((a, els, _)) => {
                arms.push(a);
                cur = els;
            }
            None => {
                arms.push(cur);
                break;
            }
        }
    }
    let mut guards: Vec<(usize, QueenKey)> = Vec::with_capacity(arms.len());
    for arm in arms {
        let Expr::DirectNative(contains) = arm else {
            return None;
        };
        if crate::vm_ops::core_name(contains) != Some("contains?") {
            return None;
        }
        let [Expr::Local(s), key] = contains.args.as_slice() else {
            return None;
        };
        if !(base + 3..base + 6).contains(s) {
            return None;
        }
        guards.push((*s, queen_key_match(key, r, c)?));
        sites.push(contains);
    }
    Some(guards)
}

/// An `nq_step_shape` recursive call: `(self n (inc r) (conj
/// cur c) a3 a4 a5)`. Returns the var and the set args.
fn nq_step_recur<'e>(
    call_e: &'e Expr,
    base: usize,
    r: usize,
    c: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<(&'e clj_value::Var, [&'e Expr; 3])> {
    let Expr::Invoke { head, args, .. } = call_e else {
        return None;
    };
    let Expr::Global(var) = head.as_ref() else {
        return None;
    };
    let [an, ar, acur, a3, a4, a5] = args.as_slice() else {
        return None;
    };
    let Expr::Local(nu) = an else {
        return None;
    };
    if *nu != base {
        return None;
    };
    let Expr::DirectNative(inc) = ar else {
        return None;
    };
    if crate::vm_ops::core_name(inc) != Some("inc") {
        return None;
    }
    let [Expr::Local(ir)] = inc.args.as_slice() else {
        return None;
    };
    if *ir != r {
        return None;
    }
    sites.push(inc);
    let Expr::DirectNative(conj) = acur else {
        return None;
    };
    if crate::vm_ops::core_name(conj) != Some("conj") {
        return None;
    }
    let [Expr::Local(cc), Expr::Local(ck)] = conj.args.as_slice() else {
        return None;
    };
    if *cc != base + 2 || *ck != c {
        return None;
    }
    sites.push(conj);
    Some((var, [a3, a4, a5]))
}

/// `nq_step_shape` set conjs: each repeats some guard key over
/// its set (it is what the driver places — guards only check).
/// Returns the three placed keys.
fn nq_step_conjs<'e>(
    args: [&'e Expr; 3],
    guards: &[(usize, QueenKey)],
    base: usize,
    r: usize,
    c: usize,
    sites: &mut Vec<&'e DirectCall>,
) -> Option<[QueenKey; 3]> {
    let mut conjs: Vec<QueenKey> = Vec::with_capacity(3);
    for (i, a) in args.iter().enumerate() {
        let Expr::DirectNative(conj) = *a else {
            return None;
        };
        if crate::vm_ops::core_name(conj) != Some("conj") {
            return None;
        };
        let [Expr::Local(cs), ck] = conj.args.as_slice() else {
            return None;
        };
        if *cs != base + 3 + i {
            return None;
        }
        let want = queen_key_match(ck, r, c)?;
        if !guards.iter().any(|(s, k)| *s == *cs && *k == want) {
            return None;
        }
        conjs.push(want);
        sites.push(conj);
    }
    // Three args push exactly three keys.
    Some([conjs[0].clone(), conjs[1].clone(), conjs[2].clone()])
}

fn nq_step_shape(e: &Expr, base: usize) -> Option<NqStep<'_>> {
    let (mapcat, range, fbody) = nq_step_head(e, base)?;
    let Expr::If { test, then, els } = fbody else {
        return None;
    };
    // The column binds past the six params (calls bind nothing).
    let c = base + 6;
    let r = base + 1;
    let mut sites: Vec<&DirectCall> = vec![mapcat, range];
    let guards = nq_step_guards(test.as_ref(), r, c, base, &mut sites)?;
    // Prune branch `[]` (either side) versus the recursive call:
    // `[]` on `then` prunes on a guard hit, on `else` on a miss.
    let (call_e, hit_prunes) = match (then.as_ref(), els.as_ref()) {
        (call, Expr::VecLit(items, None)) if items.is_empty() => (call, false),
        (Expr::VecLit(items, None), call) if items.is_empty() => (call, true),
        _ => return None,
    };
    // The recursive call (a general invoke through one var).
    let (var, set_args) = nq_step_recur(call_e, base, r, c, &mut sites)?;
    let conj = nq_step_conjs(set_args, &guards, base, r, c, &mut sites)?;
    Some(NqStep {
        var: var.clone(),
        guards: guards
            .into_iter()
            .map(|(s, k)| (s - (base + 3), k))
            .collect(),
        conj,
        hit_prunes,
        sites,
    })
}

/// One `nq_base_walk` compound form (`if`, `do`, and plain
/// collection literals): `None` for any other form.
fn nq_base_form(e: &Expr, cur: usize) -> Option<bool> {
    match e {
        Expr::If { test, then, els } => {
            Some(nq_base_walk(test, cur) && nq_base_walk(then, cur) && nq_base_walk(els, cur))
        }
        Expr::Do(body) => Some(body.iter().all(|e| nq_base_walk(e, cur))),
        Expr::VecLit(items, None) => Some(items.iter().all(|e| nq_base_walk(e, cur))),
        Expr::SetLit(items, None) => Some(items.iter().all(|e| nq_base_walk(e, cur))),
        Expr::MapLit(pairs, None) => Some(
            pairs
                .iter()
                .all(|(k, v)| nq_base_walk(k, cur) && nq_base_walk(v, cur)),
        ),
        _ => None,
    }
}

/// Whether `e` reads only the `cur` local (direct calls and
/// invokes recurse; anything effectful or out-of-range fails).
fn nq_base_walk(e: &Expr, cur: usize) -> bool {
    if let Some(ok) = nq_base_form(e, cur) {
        return ok;
    }
    match e {
        Expr::Local(i) => *i == cur,
        Expr::Literal(_) | Expr::Quote(_) | Expr::VarRef(_) | Expr::Global(_) => true,
        Expr::DirectNative(call) => call.args.iter().all(|e| nq_base_walk(e, cur)),
        Expr::Invoke { head, args, .. } => {
            nq_base_walk(head, cur) && args.iter().all(|e| nq_base_walk(e, cur))
        }
        Expr::Throw(inner) => nq_base_walk(inner, cur),
        _ => false,
    }
}

/// Whether a base expr is driver-clean: no binders (the
/// stepping frame binds only `cur`) and no reads outside
/// literals and that `cur` (anything else — other params,
/// enclosing state, exotic forms — declines).
fn nq_base_clean(e: &Expr, base: usize) -> bool {
    nq_base_walk(e, base + 2)
}

/// One DFS row in the fused n-queens search: the row, the next
/// column to try, and the conjoined values this frame's parent
/// placed (owned here so popping a frame unplaces its entry).
#[derive(Clone, Debug)]
struct QueenFrame {
    row: i64,
    next_col: i64,
    placed: Option<[i64; 3]>,
}

/// A search base: compiled under the fn's own scope (the `Exec`
/// plus its frame size and the `cur` register; solutions run it in
/// a synthesized frame, one guarded level like ordinary), or a
/// one-arg fn of the board (the AOT kernel, [`crate::aot_kern`]).
pub(crate) enum NqBase {
    Exec {
        exec: Exec,
        nregs: usize,
        cur: usize,
    },
    Fn(Value),
}

/// The fused n-queens generator: membership counts plus a
/// window-overflow path for out-of-range keys, the path values,
/// an explicit DFS stack, and the compiled base.
pub(crate) struct QueenGen {
    n: i64,
    guards: SmallVec<[(usize, QueenKey); 4]>,
    conj: [QueenKey; 3],
    hit_prunes: bool,
    stack: Vec<QueenFrame>,
    /// Membership counts over the `[-32, 64)` window (biased by
    /// `+32`; out-of-window keys spill to `overflow`). Covers
    /// `r±c` for `n <= 32`.
    counts: [[u32; 96]; 3],
    overflow: Vec<(usize, i64)>,
    path: Vec<Value>,
    base: Arc<NqBase>,
}

impl std::fmt::Debug for QueenGen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueenGen")
            .field("n", &self.n)
            .field("guards", &self.guards)
            .field("stack", &self.stack)
            .finish_non_exhaustive()
    }
}

/// Unpack `try_nq_exec` regs: `n`, the start row, the path,
/// and the three seed sets.
fn nq_exec_regs(regs: &[Value]) -> Option<(i64, i64, Vector, Set, Set, Set)> {
    let Value::Int(n) = regs[0].clone() else {
        return None;
    };
    let Value::Int(r0) = regs[1].clone() else {
        return None;
    };
    let Value::Vector(cur0) = regs[2].clone() else {
        return None;
    };
    let Value::Set(s1) = regs[3].clone() else {
        return None;
    };
    let Value::Set(s2) = regs[4].clone() else {
        return None;
    };
    let Value::Set(s3) = regs[5].clone() else {
        return None;
    };
    Some((n, r0, cur0, s1, s2, s3))
}

/// Seed members join the counts (non-int members never match an
/// int key, like a type-strict `contains?`).
fn nq_seed_counts(search: &mut QueenGen, seeds: [&Set; 3]) {
    for (set, seed) in seeds.into_iter().enumerate() {
        for m in seed.iter() {
            if let Value::Int(v) = m {
                queen_insert(search, set, *v);
            }
        }
    }
}

fn queen_present(g: &QueenGen, set: usize, v: i64) -> bool {
    if (-32..64).contains(&v) {
        return g.counts[set][(v + 32) as usize] > 0;
    }
    g.overflow.iter().any(|&(s, x)| s == set && x == v)
}

fn queen_insert(g: &mut QueenGen, set: usize, v: i64) {
    if (-32..64).contains(&v) {
        g.counts[set][(v + 32) as usize] += 1;
    } else {
        g.overflow.push((set, v));
    }
}

fn queen_remove(g: &mut QueenGen, set: usize, v: i64) {
    if (-32..64).contains(&v) {
        g.counts[set][(v + 32) as usize] -= 1;
    } else if let Some(i) = g.overflow.iter().rposition(|&(s, x)| s == set && x == v) {
        g.overflow.swap_remove(i);
    }
}

fn queen_place(g: &mut QueenGen, c: i64, keys: &[i64; 3]) {
    g.path.push(Value::Int(c));
    for (set, &v) in keys.iter().enumerate() {
        queen_insert(g, set, v);
    }
}

fn queen_unplace(g: &mut QueenGen, keys: &[i64; 3]) {
    for (set, &v) in keys.iter().enumerate() {
        queen_remove(g, set, v);
    }
    g.path.pop();
}

/// Run a search base over one board: a `Nil`-filled frame with
/// the board at `cur`, one guarded level like an ordinary call.
fn nq_run_base(ev: &mut Evaluator, base: &NqBase, board: Value) -> Result<Value, Signal> {
    let (exec, nregs, cur) = match base {
        NqBase::Exec { exec, nregs, cur } => (exec, *nregs, *cur),
        NqBase::Fn(f) => return ev.call(f, &[board]),
    };
    let mut regs = vec![Value::Nil; nregs];
    regs[cur] = board;
    let mut frame = Frame {
        regs: &mut regs,
        up: &[],
        rec: &[],
    };
    ev.guarded_call(|ev| exec(ev, &mut frame))
}

/// The fused search over one call's args: `n`, the start row,
/// the path, and the three seed sets (`None` when an arg is not
/// an int/vector/set, or the row is past `n`: ordinary runs). A
/// row of `n` is the base value, eagerly; past `n` the ordinary
/// search never meets its test, so it stays.
pub(crate) fn nq_start(
    ev: &mut Evaluator,
    args: &[Value],
    guards: &SmallVec<[(usize, QueenKey); 4]>,
    conj: &[QueenKey; 3],
    hit_prunes: bool,
    base: &Arc<NqBase>,
) -> Option<Result<Value, Signal>> {
    let (n, r0, cur0, s1, s2, s3) = nq_exec_regs(args)?;
    if r0 == n {
        return Some(nq_run_base(ev, base, Value::Vector(cur0)));
    }
    if r0 > n {
        return None;
    }
    #[cfg(test)]
    NQ_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut search = QueenGen {
        n,
        guards: guards.clone(),
        conj: conj.clone(),
        hit_prunes,
        stack: vec![QueenFrame {
            row: r0,
            next_col: 0,
            placed: None,
        }],
        counts: [[0u32; 96]; 3],
        overflow: Vec::new(),
        path: cur0.iter().collect(),
        base: Arc::clone(base),
    };
    nq_seed_counts(&mut search, [&s1, &s2, &s3]);
    Some(Ok(crate::lazy::generate_thunk(search)))
}

/// One forced step of the fused n-queens search: advance the DFS
/// until a solution is ready (via the compiled base closure) or the
/// search exhausts. Sites and var identity are entry-checked like
/// every fused loop; a mid-search core rebind keeps baked semantics.
/// Whether the guards attack `(row, col)`: keys evaluate with
/// `or` short-circuit (the first attacked key stops evaluation,
/// exactly like ordinary).
#[inline]
fn queen_attacked(eval: &mut Evaluator, g: &QueenGen, row: i64, col: i64) -> Result<bool, Signal> {
    for (set, key) in &g.guards {
        let v = queen_key_eval(key, row, col).map_err(|e| eval.throw(e))?;
        if queen_present(g, *set, v) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Pop an exhausted column frame, unplacing its keys. Returns
/// whether the frame backtracked (the search continues up).
#[inline]
fn queen_backtrack(g: &mut QueenGen, col: i64) -> bool {
    if col >= g.n {
        let frame = g.stack.pop().expect("last exists");
        if let Some(keys) = frame.placed {
            queen_unplace(g, &keys);
        }
        return true;
    }
    false
}

/// Evaluate the conjoined keys in set order (like the call's args)
/// before anything is placed, so an error retries the same column
/// with the cursor unadvanced.
#[inline]
fn queen_conj_keys(
    eval: &mut Evaluator,
    conj: &[QueenKey; 3],
    row: i64,
    col: i64,
) -> Result<[i64; 3], Signal> {
    let mut keys = [0i64; 3];
    for (set, key) in conj.iter().enumerate() {
        keys[set] = queen_key_eval(key, row, col).map_err(|e| eval.throw(e))?;
    }
    Ok(keys)
}

/// Splice one solution (like the leaf `mapcat`): the base value's
/// first unit yields now, its tail concats ahead of the resumed
/// search; an empty base contributes nothing (`None` resumes).
fn queen_splice(
    eval: &mut Evaluator,
    g: &mut QueenGen,
    state: &Arc<Mutex<QueenGen>>,
    col: i64,
    keys: &[i64; 3],
) -> Result<Option<crate::lazy::Forced>, Signal> {
    let board = Value::Vector(Vector::from_vec(g.path.clone()));
    let sol = match nq_run_base(eval, &g.base, board) {
        Ok(v) => v,
        Err(e) => {
            queen_unplace(g, keys);
            return Err(e);
        }
    };
    let step = match crate::lazy::step_items(eval, &sol) {
        Ok(s) => s,
        Err(e) => {
            queen_unplace(g, keys);
            return Err(e);
        }
    };
    queen_unplace(g, keys);
    g.stack.last_mut().expect("last exists").next_col = col + 1;
    let Some((items, rest)) = step else {
        return Ok(None);
    };
    let search = crate::lazy::generate_thunk_shared(Arc::clone(state));
    Ok(Some(crate::lazy::Forced::Chunk {
        items: Arc::from(items),
        tail: crate::lazy::concat2(rest, search),
    }))
}

pub(crate) fn queen_step(
    eval: &mut Evaluator,
    state: Arc<Mutex<QueenGen>>,
) -> Result<crate::lazy::Forced, Signal> {
    let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let top = match g.stack.last() {
            None => return Ok(crate::lazy::Forced::Empty),
            Some(t) => t,
        };
        let (row, col) = (top.row, top.next_col);
        if queen_backtrack(&mut g, col) {
            continue;
        }
        let attacked = queen_attacked(eval, &g, row, col)?;
        let prune = if g.hit_prunes { attacked } else { !attacked };
        if prune {
            g.stack.last_mut().expect("last exists").next_col = col + 1;
            continue;
        }
        let keys = queen_conj_keys(eval, &g.conj, row, col)?;
        queen_place(&mut g, col, &keys);
        if row + 1 == g.n {
            if let Some(forced) = queen_splice(eval, &mut g, &state, col, &keys)? {
                return Ok(forced);
            }
            continue;
        }
        g.stack.last_mut().expect("last exists").next_col = col + 1;
        g.stack.push(QueenFrame {
            row: row + 1,
            next_col: 0,
            placed: Some(keys),
        });
    }
}

/// An inlined call site's scalar tier-up state: the boxed walk
/// starts fast, and past the native's own hot threshold a primed
/// scalar program (fused, unboxed) takes over through the native.
#[derive(Default)]
struct InlineTier {
    /// The program check: 0 = unknown, 1 = primed, 2 = walk.
    ready: AtomicU8,
    /// Items walked inline so far.
    items: AtomicU64,
}

/// A tiered inline walk's hot path: past the threshold with a
/// primed scalar program, the native (fused, unboxed) beats the
/// boxed walk. `Some` (hit or error) finishes the call.
fn inline_tier_up(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    tier_kit: &Option<(Operand, Arc<CompiledFun>, Arc<InlineTier>)>,
    cur: &Value,
    native: fn(&mut Evaluator, SmallVec<[Value; 4]>) -> Result<Value, crate::error::NativeError>,
) -> Option<Result<Value, Signal>> {
    let (fun_op, fun, tier) = tier_kit.as_ref()?;
    tier.items.fetch_add(walk_len(cur), Ordering::Relaxed);
    if tier_native(ev, tier, fun, 1) {
        return Some(fun_op.eval(ev, f).and_then(|f_val| {
            ev.with_native_span(span, |ev| {
                let mut args: SmallVec<[Value; 4]> = SmallVec::new();
                args.push(f_val);
                args.push(cur.clone());
                native(ev, args).map_err(|e| ev.throw(e))
            })
        }));
    }
    None
}

/// A `try_mapv_inline` boxed walk: the body per item into a
/// transient (the native's own walk; only the per-item call is
/// inlined).
fn mapv_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    cur: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        use crate::ns::signal_to_native;
        use crate::seqs::{Walk, walk_seq};
        let mut tv = clj_value::TransientVector::new();
        walk_seq(ev, cur, |ev, head| {
            set_reg(&mut f.regs[raw], head.clone());
            if let Some(bind) = bind {
                bind(ev, f).map_err(signal_to_native)?;
            }
            let mut out = Value::Nil;
            for step in body.iter() {
                out = step(ev, f).map_err(signal_to_native)?;
            }
            tv.conj(out).expect("fresh transient accepts conj");
            Ok(Walk::Continue)
        })
        .map_err(|e| ev.throw(e))?;
        Ok(Value::Vector(
            tv.persistent().expect("fresh transient is valid at freeze"),
        ))
    })
}

/// A `try_every_inline` boxed walk: the body per item until
/// the first falsy (the native's own walk; only the per-item
/// call is inlined).
fn every_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    cur: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        use crate::ns::signal_to_native;
        use crate::seqs::{Walk, walk_seq};
        let mut all = true;
        walk_seq(ev, cur, |ev, head| {
            set_reg(&mut f.regs[raw], head.clone());
            if let Some(bind) = bind {
                bind(ev, f).map_err(signal_to_native)?;
            }
            let mut out = Value::Nil;
            for step in body.iter() {
                out = step(ev, f).map_err(signal_to_native)?;
            }
            if !out.is_truthy() {
                all = false;
                return Ok(Walk::Stop);
            }
            Ok(Walk::Continue)
        })
        .map_err(|e| ev.throw(e))?;
        Ok(Value::Bool(all))
    })
}

/// One `try_mapv_multi` direct input: a vector (plus length)
/// or a counted range.
enum MultiInput {
    Vec(Vector, usize),
    Range(i64, i64, usize),
}

/// A multi-coll mapv (see `try_mapv_multi`): `(mapv f c1 c2
/// ...)` over an inlineable multi-arg anonymous fn. Returns
/// `f`, the colls, and the arity.
fn mapv_multi_shape(call: &DirectCall) -> Option<(&FunExpr, &[Expr], &Arity)> {
    let (args, Some("mapv")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
        return None;
    };
    if args.len() < 3 {
        return None;
    }
    let f = &args[0];
    let colls = &args[1..];
    let Expr::Fn(fun) = f else {
        return None;
    };
    // Anonymous only: named fns analyze to `LetFn`, so the display
    // arm never fires alone — it rides the arity check's line.
    let anon = fun.display.contains("/fn--");
    let [arity] = &fun.arities[..] else {
        return None;
    };
    if !anon || arity.rest.is_some() || arity.fixed.len() != colls.len() {
        return None;
    }
    let (inlineable, _) = mapv_inlineable_nested(&arity.body);
    if !inlineable {
        return None;
    }
    Some((fun, colls, arity))
}

/// A `try_mapv_multi` native fallback: unless every coll is a
/// vector or counted range, the ordinary call on the evaluated
/// values (no re-eval). `Some` (hit or error) finishes the
/// call.
fn mapv_multi_native(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    fun_op: &Operand,
    colls: &SmallVec<[Value; 4]>,
) -> Result<Option<Value>, Signal> {
    let direct = colls
        .iter()
        .all(|coll| matches!(coll, Value::Vector(_)) || crate::seqs::long_range(coll).is_some());
    if direct {
        return Ok(None);
    }
    // The operand is a fn literal (infallible), but its type is
    // fallible, so the error propagates from this same line.
    let f_val = fun_op.eval(ev, f)?;
    Ok(Some(ev.with_native_span(span, |ev| {
        let mut args: SmallVec<[Value; 4]> = SmallVec::new();
        args.push(f_val);
        args.extend(colls.iter().cloned());
        crate::seqs::native_mapv_owned(ev, args).map_err(|e| ev.throw(e))
    })?))
}

/// One `try_mapv_multi` item: bind the `k`th heads, run the
/// body.
fn mapv_multi_item(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    k: usize,
    params: &[InlineParam],
    inputs: &[MultiInput],
    body: &[Exec],
) -> Result<Value, Signal> {
    for (param, input) in params.iter().zip(inputs) {
        let head = match input {
            MultiInput::Vec(v, _) => v.get(k).unwrap_or(Value::Nil),
            MultiInput::Range(cur, step, _) => Value::Int(cur + (k as i64) * step),
        };
        set_reg(&mut f.regs[param.raw], head);
        if let Some(bind) = &param.bind {
            bind(ev, f)?;
        }
    }
    let mut out = Value::Nil;
    for step in body.iter() {
        out = step(ev, f)?;
    }
    Ok(out)
}

/// A `try_mapv_multi` direct walk: index the colls in lockstep
/// to the shortest, collecting into a transient.
fn mapv_multi_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    colls: &SmallVec<[Value; 4]>,
    params: &[InlineParam],
    body: &[Exec],
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        let mut inputs: SmallVec<[MultiInput; 4]> = SmallVec::new();
        for coll in colls {
            if let Value::Vector(v) = coll {
                inputs.push(MultiInput::Vec(v.clone(), v.len()));
            } else {
                // Non-vectors are counted ranges here (the direct
                // check is total): the default only satisfies the
                // type, like the assert below.
                let (cur, step, n) = crate::seqs::long_range(coll).unwrap_or((0, 1, 0));
                inputs.push(MultiInput::Range(
                    cur,
                    step,
                    usize::try_from(n).unwrap_or(usize::MAX),
                ));
            }
        }
        debug_assert_eq!(inputs.len(), colls.len(), "the direct check is total");
        let mut tv = clj_value::TransientVector::new();
        let bound = inputs
            .iter()
            .map(|input| match input {
                MultiInput::Vec(_, len) => *len,
                MultiInput::Range(_, _, n) => *n,
            })
            .min()
            .unwrap_or(0);
        for k in 0..bound {
            let out = mapv_multi_item(ev, f, k, params, &inputs, body)?;
            tv.conj(out).expect("fresh transient accepts conj");
        }
        Ok(Value::Vector(
            tv.persistent().expect("fresh transient is valid at freeze"),
        ))
    })
}

/// A `try_some_inline` map walk: entries direct, like the
/// native (no seq between the map and its realization; an
/// early hit never builds the rest).
fn some_walk_map(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    m: &Map,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
) -> Result<Value, Signal> {
    let mut found = Value::Nil;
    for (key, value) in m.iter() {
        let entry = clj_value::map_entry(key.clone(), value.clone());
        set_reg(&mut f.regs[raw], entry);
        if let Some(bind) = bind {
            bind(ev, f)?;
        }
        let mut out = Value::Nil;
        for step in body {
            out = step(ev, f)?;
        }
        if out.is_truthy() {
            found = out;
            break;
        }
    }
    Ok(found)
}

/// A `try_some_inline` seq walk: the body per item until the
/// first truthy.
fn some_walk_seq(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    cur: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
) -> Result<Value, Signal> {
    use crate::ns::signal_to_native;
    use crate::seqs::{Walk, walk_seq};
    let mut found = Value::Nil;
    walk_seq(ev, cur, |ev, head| {
        set_reg(&mut f.regs[raw], head.clone());
        if let Some(bind) = bind {
            bind(ev, f).map_err(signal_to_native)?;
        }
        let mut out = Value::Nil;
        for step in body.iter() {
            out = step(ev, f).map_err(signal_to_native)?;
        }
        if out.is_truthy() {
            found = out;
            return Ok(Walk::Stop);
        }
        Ok(Walk::Continue)
    })
    .map_err(|e| ev.throw(e))?;
    Ok(found)
}

/// A `try_some_inline` boxed walk: maps direct, seqs stepped
/// (only the per-item call is inlined).
fn some_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    cur: Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        if let Value::Map(m) = &cur {
            return some_walk_map(ev, f, m, raw, bind, body);
        }
        some_walk_seq(ev, f, cur, raw, bind, body)
    })
}

/// An inlineable reduce's parts (see `try_reduce_inline`).
struct ReduceInline<'e> {
    /// The `f` form and its anonymous fn.
    f: &'e Expr,
    fun: &'e FunExpr,
    init: &'e Expr,
    coll: &'e Expr,
    body: &'e [Expr],
    acc_pat: &'e Pattern,
    elem_pat: &'e Pattern,
    /// Whether the body may tier.
    tiered: bool,
}

/// An inlineable reduce (see `try_reduce_inline`): `(reduce
/// f init coll)` over a two-arg anonymous fn.
fn reduce_inline_shape(call: &DirectCall) -> Option<ReduceInline<'_>> {
    let ([f, init, coll], Some("reduce")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
    else {
        return None;
    };
    let (fun, arity) = anon_fn_arity(f)?;
    let [acc_pat, elem_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let (inlineable, has_call) = mapv_inlineable_strict(&arity.body);
    if !inlineable {
        return None;
    }
    let tiered =
        has_call && matches!(acc_pat, Pattern::Symbol(_)) && matches!(elem_pat, Pattern::Symbol(_));
    Some(ReduceInline {
        f,
        fun,
        init,
        coll,
        body: &arity.body,
        acc_pat,
        elem_pat,
        tiered,
    })
}

/// A `try_reduce_inline` eduction: eductions complete through
/// the native on the evaluated values. `Some` (hit or error)
/// finishes the call.
fn reduce_eduction(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    fun_op: &Operand,
    acc_val: &Value,
    cur: &Value,
) -> Option<Result<Value, Signal>> {
    crate::xform::Eduction::parts(cur)
        .is_some()
        .then(|| reduce_native(ev, f, span, fun_op, acc_val, cur))
}

/// `(reduce f acc cur)` through the native on evaluated values.
fn reduce_native(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    fun_op: &Operand,
    acc_val: &Value,
    cur: &Value,
) -> Result<Value, Signal> {
    fun_op.eval(ev, f).and_then(|f_val| {
        ev.with_native_span(span, |ev| {
            let mut args: SmallVec<[Value; 4]> = SmallVec::new();
            args.push(f_val);
            args.push(acc_val.clone());
            args.push(cur.clone());
            crate::seqs::native_reduce_owned(ev, args).map_err(|e| ev.throw(e))
        })
    })
}

/// A `try_reduce_inline` long range: the scalar tier when it
/// takes, else the inline walk. Returns whether the range road
/// ran plus a finished call, if any.
fn reduce_ranged(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    fun_op: &Operand,
    acc_val: &Value,
    cur: &Value,
) -> (bool, Option<Result<Value, Signal>>) {
    // `long_range` clamps its count at zero (it fits a `usize`).
    let Some((start, step, n)) = crate::seqs::long_range(cur)
        .and_then(|(start, step, count)| Some((start, step, usize::try_from(count).ok()?)))
        .filter(|&(_, _, n)| n >= 8)
    else {
        return (false, None);
    };
    let done = fun_op
        .eval(ev, f)
        .map(|f_val| reduce_range(ev, &f_val, acc_val, start, step, n));
    (true, done.transpose())
}

/// A `try_reduce_inline` tier-up: other colls past the hot
/// threshold run the native (declined ranges walk inline).
/// `Some` (hit or error) finishes the call.
#[allow(clippy::too_many_arguments)]
fn reduce_tier_up(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    tier_kit: &Option<(Arc<CompiledFun>, Arc<InlineTier>)>,
    fun_op: &Operand,
    acc_val: &Value,
    cur: &Value,
    ranged: bool,
) -> Option<Result<Value, Signal>> {
    if ranged {
        return None;
    }
    let (fun, tier) = tier_kit.as_ref()?;
    tier.items.fetch_add(walk_len(cur), Ordering::Relaxed);
    if tier_native(ev, tier, fun, 2) {
        return Some(fun_op.eval(ev, f).and_then(|f_val| {
            ev.with_native_span(span, |ev| {
                let mut args: SmallVec<[Value; 4]> = SmallVec::new();
                args.push(f_val);
                args.push(acc_val.clone());
                args.push(cur.clone());
                crate::seqs::native_reduce_owned(ev, args).map_err(|e| ev.throw(e))
            })
        }));
    }
    None
}

/// A `try_reduce_inline` boxed walk: the body per item with the
/// accumulator threaded through registers (a `reduced` step
/// stops the walk with its value, like the native).
#[allow(clippy::too_many_arguments)]
fn reduce_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    acc_val: Value,
    cur: Value,
    acc_raw: usize,
    acc_bind: &Option<Exec>,
    elem_raw: usize,
    elem_bind: &Option<Exec>,
    body: &[Exec],
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        use crate::ns::signal_to_native;
        use crate::seqs::{Walk, walk_seq};
        set_reg(&mut f.regs[acc_raw], acc_val);
        walk_seq(ev, cur, |ev, head| {
            if let Some(bind) = acc_bind {
                bind(ev, f).map_err(signal_to_native)?;
            }
            set_reg(&mut f.regs[elem_raw], head.clone());
            if let Some(bind) = elem_bind {
                bind(ev, f).map_err(signal_to_native)?;
            }
            let mut out = Value::Nil;
            for step in body.iter() {
                out = step(ev, f).map_err(signal_to_native)?;
            }
            if let Some(inner) = crate::core::as_reduced(&out) {
                set_reg(&mut f.regs[acc_raw], inner.clone());
                return Ok(Walk::Stop);
            }
            set_reg(&mut f.regs[acc_raw], out);
            Ok(Walk::Continue)
        })
        .map_err(|e| ev.throw(e))?;
        Ok(std::mem::replace(&mut f.regs[acc_raw], Value::Nil))
    })
}

/// A tuple-accumulator inline reduce (see [`tuple_tails`]): the
/// compiled init (or a literal init's items), coll, fn value (for an
/// eduction, which completes through the native), the accumulator's
/// raw register, unpack step and pattern registers, the item's
/// register and unpack, and the rewritten body.
struct TupleReduce {
    site: crate::vm_ops::Site,
    fallback: Exec,
    frozen: Vec<(usize, usize, usize)>,
    init: Operand,
    items: Option<Vec<Operand>>,
    coll: Operand,
    fun: Operand,
    span: Span,
    acc: (usize, Option<Exec>, Arc<[usize]>),
    elem: (usize, Option<Exec>),
    body: Vec<Exec>,
}

/// A tuple reduce's starting accumulator: a value to unpack, or a
/// literal init's items for the pattern's registers.
enum TupleInit {
    Value(Value),
    Items(SmallVec<[Value; 4]>),
}

impl TupleReduce {
    fn run(&self, ev: &mut Evaluator, f: &mut Frame<'_>) -> Result<Value, Signal> {
        if !self.site.valid(ev) {
            return (self.fallback)(ev, f);
        }
        freeze_regs(f, &self.frozen);
        let init = match &self.items {
            Some(ops) => {
                let mut vals = SmallVec::new();
                for op in ops {
                    vals.push(op.eval(ev, f)?);
                }
                TupleInit::Items(vals)
            }
            None => TupleInit::Value(self.init.eval(ev, f)?),
        };
        let cur = self.coll.eval(ev, f)?;
        if crate::xform::Eduction::parts(&cur).is_some() {
            let acc_val = match init {
                TupleInit::Value(v) => v,
                TupleInit::Items(vals) => Value::Vector(Vector::from_vec(vals.into_vec())),
            };
            return reduce_native(ev, f, self.span, &self.fun, &acc_val, &cur);
        }
        let (acc_raw, acc_bind, regs) = &self.acc;
        let (elem_raw, elem_bind) = &self.elem;
        let acc = (*acc_raw, acc_bind, &regs[..]);
        reduce_walk_tuple(
            ev, f, self.span, init, cur, acc, *elem_raw, elem_bind, &self.body,
        )
    }
}

/// [`reduce_walk`] over a tuple accumulator (see [`tuple_tails`]): a
/// tail that builds the next tuple writes the pattern's registers and
/// signals `recur`, so the next item skips the unpack; any other tail
/// value (a `reduced` one included) takes the general path and unpacks
/// before the next item. A walk ending on a written tuple answers it as
/// the vector the literal would have built.
#[allow(clippy::too_many_arguments)]
fn reduce_walk_tuple(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    init: TupleInit,
    cur: Value,
    (acc_raw, acc_bind, regs): (usize, &Option<Exec>, &[usize]),
    elem_raw: usize,
    elem_bind: &Option<Exec>,
    body: &[Exec],
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        use crate::ns::signal_to_native;
        use crate::seqs::{Walk, walk_seq};
        let mut written = tuple_seed(f, init, acc_raw, regs);
        walk_seq(ev, cur, |ev, head| {
            if let (false, Some(bind)) = (written, acc_bind) {
                bind(ev, f).map_err(signal_to_native)?;
            }
            set_reg(&mut f.regs[elem_raw], head.clone());
            if let Some(bind) = elem_bind {
                bind(ev, f).map_err(signal_to_native)?;
            }
            let Some(out) = tuple_body(ev, f, body)? else {
                written = true;
                return Ok(Walk::Continue);
            };
            written = false;
            Ok(tuple_acc(f, acc_raw, out))
        })
        .map_err(|e| ev.throw(e))?;
        if written {
            let items = regs
                .iter()
                .map(|r| std::mem::replace(&mut f.regs[*r], Value::Nil));
            return Ok(Value::Vector(Vector::from_vec(items.collect())));
        }
        Ok(std::mem::replace(&mut f.regs[acc_raw], Value::Nil))
    })
}

/// Seed a tuple reduce (see [`reduce_walk_tuple`]): a value into the
/// accumulator's raw register, or a literal init's items into the
/// pattern's registers (`true`: written).
fn tuple_seed(f: &mut Frame<'_>, init: TupleInit, acc_raw: usize, regs: &[usize]) -> bool {
    match init {
        TupleInit::Value(v) => {
            set_reg(&mut f.regs[acc_raw], v);
            false
        }
        TupleInit::Items(vals) => {
            for (r, v) in regs.iter().zip(vals) {
                set_reg(&mut f.regs[*r], v);
            }
            true
        }
    }
}

/// Run a tuple reduce's body once: `None` when a tail wrote the
/// tuple (its `recur`), else the tail's value.
fn tuple_body(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    body: &[Exec],
) -> Result<Option<Value>, NativeError> {
    let mut out = Value::Nil;
    for step in body {
        match step(ev, f) {
            Ok(v) => out = v,
            Err(Signal::Recur(_)) => return Ok(None),
            Err(e) => return Err(crate::ns::signal_to_native(e)),
        }
    }
    Ok(Some(out))
}

/// A tuple reduce's general tail value into the accumulator's raw
/// register: a `reduced` one stops the walk with its value.
fn tuple_acc(f: &mut Frame<'_>, acc_raw: usize, out: Value) -> crate::seqs::Walk {
    use crate::seqs::Walk;
    let stop = crate::core::as_reduced(&out).cloned();
    let walk = if stop.is_some() {
        Walk::Stop
    } else {
        Walk::Continue
    };
    set_reg(&mut f.regs[acc_raw], stop.unwrap_or(out));
    walk
}

/// A reduce fn body over a `[s1 .. sn]` accumulator (plain symbols, no
/// rest or `:as`) with each tail `n`-item vector literal rewritten as a
/// `recur` into the pattern's registers: the scalar replacement of the
/// tuple (no vector built per item, no unpack of it on the next).
/// `None` when no tail builds such a tuple.
fn tuple_tails(pat: &Pattern, body: &[Expr]) -> Option<(usize, Vec<Expr>)> {
    let Pattern::Vec(v) = pat else {
        return None;
    };
    let plain = v.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_)));
    if !plain || v.rest.is_some() || v.as_sym.is_some() {
        return None;
    }
    let n = v.fixed.len();
    let mut body = body.to_vec();
    let mut hits = 0;
    if let Some(last) = body.last_mut() {
        retail(last, n, &mut hits);
    }
    (hits > 0).then_some((n, body))
}

/// Rewrite `e`'s tail `n`-item vector literals as `recur`s (see
/// [`tuple_tails`]). Inline reduce bodies never recur themselves
/// (`mapv_inlineable_strict`), so every `recur` here is a rewrite.
fn retail(e: &mut Expr, n: usize, hits: &mut usize) {
    debug_assert!(!matches!(e, Expr::Recur(_)), "inline bodies do not recur");
    match e {
        Expr::VecLit(items, None) if items.len() == n => {
            *e = Expr::Recur(std::mem::take(items));
            *hits += 1;
        }
        Expr::If { then, els, .. } => {
            retail(then, n, hits);
            retail(els, n, hits);
        }
        Expr::Do(body) | Expr::Let { body, .. } => {
            if let Some(last) = body.last_mut() {
                retail(last, n, hits);
            }
        }
        Expr::CaseStar { default, cases, .. } => {
            retail(default, n, hits);
            for (_, _, then) in cases.iter_mut() {
                retail(then, n, hits);
            }
        }
        _ => {}
    }
}

/// One `try_doseq_print` part: the row item or a hoisted
/// read.
enum DoseqPart {
    Item,
    Hoist(crate::vm_ops::InPlace),
}

/// A printable doseq (see `try_doseq_print`): `(dorun (map
/// (fn [x] (print arg)) coll))`. Returns the collection, the
/// print call, and the printed arg.
pub(crate) fn doseq_print_shape(
    call: &DirectCall,
) -> Option<(&Expr, &DirectCall, &DirectCall, &Expr)> {
    let ([for_form], Some("dorun")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
        return None;
    };
    let Expr::DirectNative(map) = for_form else {
        return None;
    };
    if crate::vm_ops::core_name(map) != Some("map") {
        return None;
    }
    let [pred, coll] = map.args.as_slice() else {
        return None;
    };
    let arity = fn_arity_shape(pred)?;
    let [pat] = arity.fixed.as_slice() else {
        return None;
    };
    if !matches!(pat, Pattern::Symbol(_)) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    // The expansion wraps the body in a `do`.
    let body = match body {
        Expr::Do(inner) => match inner.as_slice() {
            [one] => one,
            _ => return None,
        },
        other => other,
    };
    let Expr::DirectNative(print) = body else {
        return None;
    };
    if crate::vm_ops::core_name(print) != Some("print") {
        return None;
    }
    let [arg] = print.args.as_slice() else {
        return None;
    };
    Some((coll, map, print, arg))
}

/// `try_doseq_print` parts: a bare item or `(str ...)` parts
/// over the item and hoisted reads. Returns the parts and the
/// `str` call, if any.
fn doseq_print_parts<'e>(
    compiler: &mut Compiler,
    arg: &'e Expr,
    base: usize,
) -> Option<(Vec<DoseqPart>, Option<&'e DirectCall>)> {
    let mut parts: Vec<DoseqPart> = Vec::new();
    let mut str_call: Option<&DirectCall> = None;
    if let Expr::DirectNative(scall) = arg {
        if crate::vm_ops::core_name(scall) != Some("str") {
            return None;
        }
        str_call = Some(scall);
        for p in &scall.args {
            if let Expr::Local(i) = p {
                if *i == base {
                    parts.push(DoseqPart::Item);
                    continue;
                }
            }
            parts.push(DoseqPart::Hoist(compiler.in_place(p)?));
        }
    } else if let Expr::Local(i) = arg {
        if *i != base {
            return None;
        }
        parts.push(DoseqPart::Item);
    } else {
        return None;
    }
    Some((parts, str_call))
}

/// `try_doseq_print` hoisted values in part order (items
/// resolve per row).
fn doseq_hov(f: &Frame<'_>, parts: &[DoseqPart]) -> Vec<Option<Value>> {
    let mut hov: Vec<Option<Value>> = Vec::with_capacity(parts.len());
    for p in parts {
        match p {
            DoseqPart::Item => hov.push(None),
            DoseqPart::Hoist(ip) => hov.push(Some(ip.get(f).clone())),
        }
    }
    hov
}

/// Print one `try_doseq_print` row: a bare item (`(print x)`)
/// as `print` renders it, else the `str` of the parts (`None`
/// is the item).
fn doseq_push_row(
    ev: &mut Evaluator,
    line: &mut String,
    hov: Option<&[Option<Value>]>,
    head: &Value,
) -> Result<(), Signal> {
    let Some(hov) = hov else {
        return crate::io::print_value(ev, head).map_err(|e| ev.throw(e));
    };
    line.clear();
    for pv in hov {
        let v = match pv {
            None => head,
            Some(v) => v,
        };
        crate::core::str_push(line, ev, v).map_err(|e| ev.throw(e))?;
    }
    crate::io::print_str(ev, line).map_err(|e| ev.throw(e))
}

/// One printable doseq's walk (`try_doseq_print`, the AOT
/// `__k-dprint`): each row printed in order (vectors read
/// direct, seqs stepped). `hov` is the `str` parts' values
/// (`None` a bare item).
pub(crate) fn doseq_print_rows(
    ev: &mut Evaluator,
    coll: Value,
    hov: Option<&[Option<Value>]>,
) -> Result<Value, Signal> {
    use crate::seqs::{Walk, walk_seq};
    let mut line = String::new();
    if let Value::Vector(v) = &coll {
        let len = v.len();
        let mut i = 0;
        while i < len {
            let step = v.read_at(i, |entry| Some(doseq_push_row(ev, &mut line, hov, entry)));
            // `i < len`, so the read always lands.
            step.unwrap_or(Ok(()))?;
            i += 1;
        }
    } else {
        use crate::ns::signal_to_native;
        walk_seq(ev, coll, |ev, head| {
            doseq_push_row(ev, &mut line, hov, head).map_err(signal_to_native)?;
            Ok(Walk::Continue)
        })
        .map_err(|e| ev.throw(e))?;
    }
    Ok(Value::Nil)
}

/// A walk's estimated item count (O(1), never forcing): counted
/// colls report their size, anything else counts one walk.
fn walk_len(coll: &Value) -> u64 {
    match coll {
        Value::Vector(v) => v.len() as u64,
        Value::Map(m) => m.len_opt().unwrap_or(1) as u64,
        Value::Str(s) => s.len() as u64,
        _ => crate::seqs::long_range(coll).map_or(1, |(_, _, n)| n.max(0) as u64),
    }
}

/// Whether the site runs natively: [`HOT`] items already walked
/// inline (the native's own hot threshold, in items) and the fn's
/// scalar program primed. Priming compiles the native path's own
/// program (cached in the arity), so tiering up skips its warmup;
/// cold sites never prime.
fn tier_native(ev: &Evaluator, tier: &InlineTier, fun: &CompiledFun, argc: usize) -> bool {
    if tier.items.load(Ordering::Relaxed) < u64::from(HOT) {
        return false;
    }
    let mut ready = tier.ready.load(Ordering::Relaxed);
    if ready == 0 {
        let primed = fun
            .arities
            .first()
            .and_then(|a| a.scalar.as_ref())
            .and_then(|s| s.program(ev, fun, argc))
            .is_some();
        ready = if primed { 1 } else { 2 };
        tier.ready.store(ready, Ordering::Relaxed);
    }
    ready == 1
}

/// A countable filter (see `try_count_filter`): `(count (filter
/// pred coll))` over a one-arg anonymous fn with an inlineable
/// body. Returns the filter call, the element pattern, the
/// collection, and the predicate body.
fn count_filter_shape(call: &DirectCall) -> Option<(&DirectCall, &Pattern, &Expr, &[Expr])> {
    let ([filtered], Some("count")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
        return None;
    };
    let filter = core_call(filtered, "filter", 2)?;
    // Two args: `core_call` pinned the arity.
    let (pred, coll) = (&filter.args[0], &filter.args[1]);
    let arity = fn_arity_shape(pred)?;
    let [elem_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let (inlineable, _) = mapv_inlineable_strict(&arity.body);
    if !inlineable {
        return None;
    }
    Some((filter, elem_pat, coll, &arity.body))
}

/// Count `coll`'s items whose inlined `body` is truthy (see
/// `try_count_filter`): maps walk entries direct, like the native;
/// everything else walks its seq.
fn count_filter_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    cur: Value,
    raw: usize,
    bind: Option<&Exec>,
    body: &[Exec],
) -> Result<usize, crate::error::NativeError> {
    use crate::ns::signal_to_native;
    use crate::seqs::{Walk, walk_seq};
    let mut run_body =
        |ev: &mut Evaluator, item: Value| -> Result<bool, crate::error::NativeError> {
            set_reg(&mut f.regs[raw], item);
            if let Some(bind) = bind {
                bind(ev, f).map_err(signal_to_native)?;
            }
            let mut out = Value::Nil;
            for step in body.iter() {
                out = step(ev, f).map_err(signal_to_native)?;
            }
            Ok(out.is_truthy())
        };
    if let Value::Map(m) = &cur {
        let mut n: usize = 0;
        for (key, value) in m.iter() {
            let entry = clj_value::map_entry(key.clone(), value.clone());
            if run_body(ev, entry)? {
                n += 1;
            }
        }
        return Ok(n);
    }
    let mut n: usize = 0;
    walk_seq(ev, cur, |ev, head| {
        if run_body(ev, head.clone())? {
            n += 1;
        }
        Ok(Walk::Continue)
    })?;
    Ok(n)
}

/// A count-eq's compared sides: one element-param read and one
/// hoistable form, in `(x, e)` order.
fn count_eq_sides<'e>(
    a: &'e Expr,
    b: &'e Expr,
    base: usize,
    total: usize,
) -> Option<(&'e Expr, &'e Expr)> {
    let in_range = |e: &Expr| matches!(e, Expr::Local(i) if *i >= base && *i < base + total);
    if in_range(a) && count_eq_hoistable(b, base, total) {
        Some((a, b))
    } else if in_range(b) && count_eq_hoistable(a, base, total) {
        Some((b, a))
    } else {
        None
    }
}

/// Whether `e` may hoist out of a count-eq body: locals outside
/// the element params, literals, and side-effect-free calls over
/// those (arithmetic, casts, bit ops, comparisons, predicates — no
/// invokes, loops, IO, or seq-forcing). Anything else evaluates per
/// item on the inline road instead.
fn count_eq_hoistable(e: &Expr, base: usize, total: usize) -> bool {
    match e {
        Expr::Local(i) => *i < base || *i >= base + total,
        Expr::Literal(_) => true,
        Expr::DirectNative(call) => {
            let Some(name) = crate::vm_ops::core_name(call) else {
                return false;
            };
            if !matches!(
                name,
                "char"
                    | "int"
                    | "long"
                    | "double"
                    | "float"
                    | "short"
                    | "byte"
                    | "boolean"
                    | "+"
                    | "-"
                    | "*"
                    | "/"
                    | "quot"
                    | "rem"
                    | "mod"
                    | "inc"
                    | "dec"
                    | "min"
                    | "max"
                    | "="
                    | "not="
                    | "<"
                    | ">"
                    | "<="
                    | ">="
                    | "zero?"
                    | "pos?"
                    | "neg?"
                    | "even?"
                    | "odd?"
                    | "nil?"
                    | "some?"
                    | "true?"
                    | "false?"
                    | "string?"
                    | "keyword?"
                    | "symbol?"
                    | "char?"
                    | "int?"
                    | "number?"
                    | "bit-and"
                    | "bit-or"
                    | "bit-xor"
                    | "bit-not"
                    | "bit-shift-left"
                    | "bit-shift-right"
                    | "unsigned-bit-shift-right"
                    | "bit-clear"
                    | "bit-set"
                    | "bit-flip"
                    | "bit-test"
            ) {
                return false;
            }
            call.args.iter().all(|a| count_eq_hoistable(a, base, total))
        }
        _ => false,
    }
}

/// A count-eq `E`'s resolution: unevaluated, a char, or not.
#[derive(Clone, Copy)]
enum EqResolve {
    Pending,
    Char(char),
    Other,
}

/// One `count_eq_walk` item: bind it, resolve `E` on the first
/// one, and count direct char hits. `false` (a non-char `E`)
/// stops the walk for the count-filter road.
#[allow(clippy::too_many_arguments)]
fn count_eq_item(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    item: Value,
    raw: usize,
    bind: Option<&Exec>,
    x: &crate::vm_ops::InPlace,
    e_op: &Operand,
    resolve: &mut EqResolve,
    n: &mut usize,
) -> Result<bool, crate::error::NativeError> {
    use crate::ns::signal_to_native;
    set_reg(&mut f.regs[raw], item);
    if let Some(bind) = bind {
        bind(ev, f).map_err(signal_to_native)?;
    }
    if matches!(*resolve, EqResolve::Pending) {
        match e_op.eval(ev, f).map_err(signal_to_native)? {
            Value::Char(ch) => *resolve = EqResolve::Char(ch),
            _ => {
                *resolve = EqResolve::Other;
                return Ok(false);
            }
        }
    }
    // `E` resolved to a char above (anything else returned).
    let hit = matches!((*resolve, x.get(f)), (EqResolve::Char(ch), Value::Char(c)) if *c == ch);
    *n += usize::from(hit);
    Ok(true)
}

/// Count `coll`'s items equal to the hoisted `E` (see `try_count_eq`):
/// `E` evaluates lazily on the first item (an empty coll never
/// evaluates it), a char `E` counts by direct comparison, and
/// anything else runs the count-filter road over the same value.
#[allow(clippy::too_many_arguments)]
fn count_eq_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    cur: Value,
    raw: usize,
    bind: Option<&Exec>,
    x: &crate::vm_ops::InPlace,
    e_op: &Operand,
    body: &[Exec],
) -> Result<usize, crate::error::NativeError> {
    use crate::seqs::{Walk, walk_seq};
    let backup = cur.clone();
    let mut resolve = EqResolve::Pending;
    let mut n: usize = 0;
    if let Value::Map(m) = &cur {
        for (key, value) in m.iter() {
            let entry = clj_value::map_entry(key.clone(), value.clone());
            if !count_eq_item(ev, f, entry, raw, bind, x, e_op, &mut resolve, &mut n)? {
                break;
            }
        }
    } else {
        walk_seq(ev, cur, |ev, head| {
            if count_eq_item(
                ev,
                f,
                head.clone(),
                raw,
                bind,
                x,
                e_op,
                &mut resolve,
                &mut n,
            )? {
                Ok(Walk::Continue)
            } else {
                Ok(Walk::Stop)
            }
        })?;
    }
    match resolve {
        EqResolve::Other => count_filter_walk(ev, f, backup, raw, bind, body),
        _ => Ok(n),
    }
}

/// A RED-gateway reduce's params: the seven arrival re-reads plus
/// the two scale globals (see [`redgw_shape`]).
struct RedParams {
    wqn: i64,
    wqd: i64,
    mn: i64,
    mx: i64,
    pn: i64,
    pd: i64,
    cap: i64,
    scale: i64,
    m: i64,
    /// The program's LCG step `(+ (* lcg_mul rng) lcg_add)`.
    lcg_mul: i64,
    lcg_add: i64,
}

/// The five fields `red-advance`/`red-arrive` thread through `st`.
#[derive(Clone, Copy)]
struct RedState {
    q: i64,
    avg: i64,
    now: i64,
    count: i64,
    rng: i64,
}

/// A RED-gateway walk's state: native fields plus the growing output,
/// or the materialized accumulator once an item needs the ordinary
/// road (exactly like [`UpdRedState`]).
enum RedWalk {
    Native {
        acc: Value,
        st: Map,
        st_meta: Option<Map>,
        params: Box<RedParams>,
        state: RedState,
        o_base: Vec<Value>,
        o_meta: Option<Map>,
        touched: bool,
    },
    Vals(Value),
}

/// Floored `mod` (the sign follows the divisor; `b != 0`): the
/// correction adds `b` to a remainder strictly inside `(-|b|,
/// |b|)` of the opposite sign, so `r + b` stays inside
/// `(-|b|, |b|)` and cannot overflow.
fn red_mod(a: i64, b: i64) -> i64 {
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) {
        r + b
    } else {
        r
    }
}

/// One `red-advance` tick loop over `t`, in evaluation order (the
/// `quot` wraps `MIN / -1` like the native; anything else checked
/// throws the native's error).
fn red_advance(p: &RedParams, s: &mut RedState, t: i64) -> Result<(), NativeError> {
    let over = || NativeError::new(ThrowClass::ArithmeticException, "long overflow".to_owned());
    let div0 = || NativeError::new(ThrowClass::ArithmeticException, "/ by zero".to_owned());
    while s.now <= t {
        if s.q > 0 {
            s.q -= 1;
        } else {
            let d = p.wqd.checked_sub(p.wqn).ok_or_else(over)?;
            let num = s.avg.checked_mul(d).ok_or_else(over)?;
            if p.wqd == 0 {
                return Err(div0());
            }
            s.avg = num.wrapping_div(p.wqd);
        }
        s.now = s.now.checked_add(1).ok_or_else(over)?;
    }
    Ok(())
}

/// The checked `long overflow` (C1: always checked, never wraps).
fn red_over() -> NativeError {
    NativeError::new(ThrowClass::ArithmeticException, "long overflow".to_owned())
}

/// The integer `/ by zero` (`quot` int path) and `Divide by zero`
/// (`mod` int path).
fn red_div0() -> NativeError {
    NativeError::new(ThrowClass::ArithmeticException, "/ by zero".to_owned())
}

fn red_divz() -> NativeError {
    NativeError::new(ThrowClass::ArithmeticException, "Divide by zero".to_owned())
}

/// One `red-arrive` step: `Ok(true)` enqueues, `Ok(false)` drops
/// (checked in evaluation order, like [`red_advance`]).
fn red_arrive(p: &RedParams, s: &mut RedState) -> Result<bool, NativeError> {
    match red_arrive_head(p, s)? {
        RedHead::Done(enq) => Ok(enq),
        RedHead::Else(mns) => match red_arrive_else(p, s, mns)? {
            RedElse::Done(enq) => Ok(enq),
            RedElse::Rng { cpa, pdr, a } => red_arrive_rng(p, s, cpa, pdr, a),
        },
    }
}

/// An arrive head's verdict: decided, or falling to `:else` with
/// the already-evaluated `(* mn SCALE)` (threading it through is
/// pure — the branch test evaluated it before any `else`).
enum RedHead {
    Done(bool),
    Else(i64),
}

/// The arrive head: the averaged `avg` plus the `cap`/`mn`/`mx`
/// guards.
fn red_arrive_head(p: &RedParams, s: &mut RedState) -> Result<RedHead, NativeError> {
    let d = p.wqd.checked_sub(p.wqn).ok_or_else(red_over)?;
    let left = s.avg.checked_mul(d).ok_or_else(red_over)?;
    let wq = p.wqn.checked_mul(s.q).ok_or_else(red_over)?;
    let wqs = wq.checked_mul(p.scale).ok_or_else(red_over)?;
    let num = left.checked_add(wqs).ok_or_else(red_over)?;
    if p.wqd == 0 {
        return Err(red_div0());
    }
    s.avg = num.wrapping_div(p.wqd);
    if s.q == p.cap {
        s.count = 0;
        return Ok(RedHead::Done(false));
    }
    let mns = p.mn.checked_mul(p.scale).ok_or_else(red_over)?;
    if s.avg < mns {
        s.q = s.q.checked_add(1).ok_or_else(red_over)?;
        s.count = 0;
        return Ok(RedHead::Done(true));
    }
    let mxs = p.mx.checked_mul(p.scale).ok_or_else(red_over)?;
    if s.avg >= mxs {
        s.count = 0;
        return Ok(RedHead::Done(false));
    }
    Ok(RedHead::Else(mns))
}

/// An arrive `:else` verdict: decided, or falling to the rng draw
/// with the already-evaluated products (pure, like [`RedHead`]).
enum RedElse {
    Done(bool),
    Rng { cpa: i64, pdr: i64, a: i64 },
}

/// The arrive `:else`: the count/a/r let plus the
/// `(>= (* count pn a) (* pd r))` guard.
fn red_arrive_else(p: &RedParams, s: &mut RedState, mns: i64) -> Result<RedElse, NativeError> {
    s.count = s.count.checked_add(1).ok_or_else(red_over)?;
    let a = s.avg.checked_sub(mns).ok_or_else(red_over)?;
    let mm = p.mx.checked_sub(p.mn).ok_or_else(red_over)?;
    let r = mm.checked_mul(p.scale).ok_or_else(red_over)?;
    let cp = s.count.checked_mul(p.pn).ok_or_else(red_over)?;
    let cpa = cp.checked_mul(a).ok_or_else(red_over)?;
    let pdr = p.pd.checked_mul(r).ok_or_else(red_over)?;
    if cpa >= pdr {
        s.count = 0;
        return Ok(RedElse::Done(false));
    }
    Ok(RedElse::Rng { cpa, pdr, a })
}

/// The arrive rng draw: the LCG `mod` (its own `Divide by zero`
/// text) plus the final probabilistic guard.
fn red_arrive_rng(
    p: &RedParams,
    s: &mut RedState,
    cpa: i64,
    pdr: i64,
    a: i64,
) -> Result<bool, NativeError> {
    let g = p
        .lcg_mul
        .checked_mul(s.rng)
        .ok_or_else(red_over)?
        .checked_add(p.lcg_add)
        .ok_or_else(red_over)?;
    if p.m == 0 {
        return Err(red_divz());
    }
    s.rng = red_mod(g, p.m);
    let diff = pdr.checked_sub(cpa).ok_or_else(red_over)?;
    let l = s.rng.checked_mul(diff).ok_or_else(red_over)?;
    let mp = p.m.checked_mul(p.pn).ok_or_else(red_over)?;
    let mpa = mp.checked_mul(a).ok_or_else(red_over)?;
    if l < mpa {
        s.count = 0;
        Ok(false)
    } else {
        s.q = s.q.checked_add(1).ok_or_else(red_over)?;
        Ok(true)
    }
}

/// A RED-gateway accumulator's validated parts: the state map plus
/// the output vector's items (extra map keys ride along opaquely;
/// a sorted map stays ordinary — `insert_mut` keeps no order).
struct RedInit {
    st: Map,
    st_meta: Option<Map>,
    params: RedParams,
    state: RedState,
    o_base: Vec<Value>,
    o_meta: Option<Map>,
}

fn redgw_init(
    acc: &Value,
    keys: &[Value],
    scale: i64,
    m: i64,
    (lcg_mul, lcg_add): (i64, i64),
) -> Option<RedInit> {
    let Value::Vector(acc_v) = acc else {
        return None;
    };
    if acc_v.len() != 2 {
        return None;
    }
    let (st_v, o_v) = (acc_v.get(0)?, acc_v.get(1)?);
    let (Value::Map(st), Value::Vector(o)) = (&st_v, &o_v) else {
        return None;
    };
    if st.is_sorted() {
        return None;
    }
    let mut ints = [0i64; 12];
    for (slot, key) in keys.iter().enumerate() {
        let Value::Int(n) = st.get(key)? else {
            return None;
        };
        ints[slot] = *n;
    }
    let [wqn, wqd, mn, mx, pn, pd, cap, q, avg, count, rng, now] = ints;
    Some(RedInit {
        st: st.clone(),
        st_meta: st.meta().cloned(),
        params: RedParams {
            wqn,
            wqd,
            mn,
            mx,
            pn,
            pd,
            cap,
            scale,
            m,
            lcg_mul,
            lcg_add,
        },
        state: RedState {
            q,
            avg,
            now,
            count,
            rng,
        },
        o_base: o.iter().collect(),
        o_meta: o.meta().cloned(),
    })
}

/// Rebuild the accumulator a native walk leaves behind: the five
/// threaded fields assoc'd back over the original state map (extra
/// keys and both metas preserved, like the assoc/`conj` chain). The
/// output was appended directly to `o_base`, so materialization does
/// not need a second buffer proportional to the number of arrivals.
fn red_materialize(
    st: Map,
    st_meta: Option<Map>,
    state: &RedState,
    keys: &[Value],
    o_base: Vec<Value>,
    o_meta: Option<Map>,
) -> Value {
    let mut st = st;
    let vals = [state.q, state.avg, state.now, state.count, state.rng];
    for (key, val) in [7usize, 8, 11, 9, 10].iter().zip(vals) {
        st.insert_mut(keys[*key].clone(), Value::Int(val));
    }
    Value::Vector(clj_value::Vector::from_vec(vec![
        Value::Map(st.with_meta(st_meta)),
        Value::Vector(clj_value::Vector::from_vec(o_base).with_meta(o_meta)),
    ]))
}

/// One ordinary driver step over the suffix (see [`redgw_walk`]):
/// `reduced` short-circuits like the source walk.
fn redgw_step_vals(
    ev: &mut Evaluator,
    f: &Value,
    prepared: Option<&Prepared<'_>>,
    cur: &mut Value,
    head: &Value,
) -> Result<crate::seqs::Walk, NativeError> {
    use crate::core::as_reduced;
    use crate::seqs::{Walk, reduce_step};
    let acc_taken = std::mem::replace(cur, Value::Nil);
    let out = reduce_step(ev, f, prepared, acc_taken, head)?;
    if let Some(inner) = as_reduced(&out) {
        *cur = inner.clone();
        return Ok(Walk::Stop);
    }
    *cur = out;
    Ok(Walk::Continue)
}

/// Run a validated RED-gateway reduce (see [`try_redgw_reduce`]):
/// a closure driver over a non-eduction walks natively with
/// integer scales; anything else runs the ordinary reduce over
/// the evaluated values.
fn redgw_run(
    ev: &mut Evaluator,
    span: clj_reader::Span,
    match_: RedMatch,
    fv: Value,
    acc: Value,
    coll: Value,
) -> Result<Value, Signal> {
    let scale = ev.deref_var_cached(match_.scale.id, &match_.scale.sym);
    let m = ev.deref_var_cached(match_.m.id, &match_.m.sym);
    ev.with_native_span(span, |ev| {
        redgw_exec(ev, fv, acc, coll, (&scale, &m), &match_.names).map_err(|e| ev.throw(e))
    })
}

/// Run a RED-gateway reduce over its driver `fv` (see
/// [`redgw_run`]; the AOT entry point's shared tail): integer
/// scales over a non-eduction walk natively, anything else runs
/// the ordinary reduce.
pub(crate) fn redgw_exec(
    ev: &mut Evaluator,
    fv: Value,
    acc: Value,
    coll: Value,
    (scale, m): (&Value, &Value),
    names: &RedNames,
) -> Result<Value, NativeError> {
    let ordinary = |ev: &mut Evaluator, fv: Value, acc: Value, coll: Value| {
        let args: SmallVec<[Value; 4]> = [fv, acc, coll].into_iter().collect();
        crate::seqs::native_reduce_owned(ev, args)
    };
    if crate::xform::Eduction::parts(&coll).is_some() {
        return ordinary(ev, fv, acc, coll);
    }
    let (Value::Int(scale), Value::Int(m)) = (scale, m) else {
        return ordinary(ev, fv, acc, coll);
    };
    let Some(init) = redgw_init(&acc, &names.keys, *scale, *m, names.lcg) else {
        return ordinary(ev, fv, acc, coll);
    };
    #[cfg(test)]
    REDGW_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let lines = (&names.drop_s, &names.enq_s);
    redgw_walk(ev, &fv, acc, coll, init, &names.keys, lines)
}

/// Fold a RED-gateway reduce (see [`try_redgw_reduce`]): integer
/// arrivals step the native advance/arrive machine; the first
/// anything-else materializes the accumulator and steps the
/// driver ordinarily over the rest — each item forces exactly
/// once, in order, like the source walk.
fn redgw_walk(
    ev: &mut Evaluator,
    f: &Value,
    acc: Value,
    coll: Value,
    init: RedInit,
    keys: &[Value],
    (drop_s, enq_s): (&Value, &Value),
) -> Result<Value, NativeError> {
    use crate::seqs::{Walk, walk_seq};
    let prepared = Prepared::of(f, 2);
    let mut state = RedWalk::Native {
        acc,
        st: init.st,
        st_meta: init.st_meta,
        params: Box::new(init.params),
        state: init.state,
        o_base: init.o_base,
        o_meta: init.o_meta,
        touched: false,
    };
    walk_seq(ev, coll, |ev, head| {
        if let RedWalk::Native {
            params,
            state: st,
            o_base,
            touched,
            ..
        } = &mut state
        {
            if let Value::Int(t) = head {
                *touched = true;
                red_advance(params, st, *t)?;
                o_base.push(if red_arrive(params, st)? {
                    enq_s.clone()
                } else {
                    drop_s.clone()
                });
                return Ok(Walk::Continue);
            }
        }
        // A non-int under `Native`, or any item under `Vals`.
        let mut cur = match std::mem::replace(&mut state, RedWalk::Vals(Value::Nil)) {
            RedWalk::Native {
                st,
                st_meta,
                state: stt,
                o_base,
                o_meta,
                ..
            } => red_materialize(st, st_meta, &stt, keys, o_base, o_meta),
            RedWalk::Vals(cur) => cur,
        };
        let walk = redgw_step_vals(ev, f, prepared.as_ref(), &mut cur, head);
        state = RedWalk::Vals(cur);
        walk
    })?;
    match state {
        RedWalk::Native {
            acc,
            touched: false,
            ..
        } => Ok(acc),
        RedWalk::Native {
            st,
            st_meta,
            state: stt,
            o_base,
            o_meta,
            ..
        } => Ok(red_materialize(st, st_meta, &stt, keys, o_base, o_meta)),
        RedWalk::Vals(v) => Ok(v),
    }
}

/// Compile one analyzed top-level form.
pub(crate) fn compile_top(expr: &Expr) -> TopCode {
    let mut c = Compiler {
        scopes: vec![Scope::new(0, Vec::new())],
        in_inline_body: false,
    };
    c.scopes[0].last = crate::vm_live::last_uses(std::slice::from_ref(expr), 0, 0);
    let exec = c.compile(expr);
    TopCode {
        nregs: c.scopes[0].nregs,
        exec,
    }
}

/// Run a compiled top-level form (no captured values, no group).
pub(crate) fn run_top(eval: &mut Evaluator, code: &TopCode) -> Result<Value, Signal> {
    let mut regs: SmallVec<[Value; 8]> = SmallVec::new();
    regs.resize(code.nregs, Value::Nil);
    let mut frame = Frame {
        regs: &mut regs,
        up: &[],
        rec: &[],
    };
    (code.exec)(eval, &mut frame)
}

/// The native preorder depth cap (see [`ts_build_run`]): past
/// it the ordinary recursion answers (whatever it does, including
/// running fine — the abort only costs speed, never exactness).
const TS_DEPTH_MAX: usize = 1000;

/// One `[v left right]` node value.
fn ts_vec3(v: i64, l: Value, r: Value) -> Value {
    Value::Vector(clj_value::Vector::from_vec(vec![Value::Int(v), l, r]))
}

/// Build `[node next-pos]` natively over the token vector
/// (preorder, iterative): `None` (out of bounds, a non-string or
/// unparsable token, past the depth cap) runs the ordinary body
/// over the same args — the scan is pure, so the abort answers
/// exactly like the source call, errors included.
pub(crate) fn ts_build_run(toks: &Vector, mut idx: usize, null_tok: &str) -> Option<Value> {
    #[cfg(test)]
    TSBUILD_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut stack: Vec<(i64, Option<Value>)> = Vec::new();
    let mut node: Option<Value> = None;
    loop {
        while let Some(n) = node.take() {
            match stack.pop() {
                None => {
                    let end = i64::try_from(idx).ok()?;
                    return Some(Value::Vector(clj_value::Vector::from_vec(vec![
                        n,
                        Value::Int(end),
                    ])));
                }
                Some((v, None)) => {
                    stack.push((v, Some(n)));
                    break;
                }
                Some((v, Some(l))) => {
                    node = Some(ts_vec3(v, l, n));
                }
            }
        }
        let tok = toks.get(idx)?;
        let Value::Str(s) = &tok else {
            return None;
        };
        if s.as_ref() == null_tok {
            node = Some(Value::Nil);
        } else {
            let v = crate::core::parse_long_str(s)?;
            if stack.len() >= TS_DEPTH_MAX {
                return None;
            }
            stack.push((v, None));
        }
        idx += 1;
    }
}

/// Drain a level-order queue loop (see [`try_ts_level`]): nils
/// push the tombstone, `[v left right]` int-nodes push their
/// children plus `(str v)`; the first anything-else seeds the
/// ordinary loop with the queue and accumulator as they stand —
/// exactly the state the source walk holds there.
fn ts_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    q0: Value,
    acc0: Value,
    fallback: &LoopCode,
    tomb: &Value,
) -> Result<Value, Signal> {
    match ts_drain(q0, acc0, tomb) {
        TsDrain::Done(v) => Ok(v),
        TsDrain::Seed(q, acc) => run_loop_seeded2(ev, f, fallback, q, acc),
    }
}

/// A level-order drain's outcome (see [`ts_drain`]): the loop's
/// answer, or the state to seed the ordinary loop with.
pub(crate) enum TsDrain {
    Done(Value),
    Seed(Value, Value),
}

/// Drain a level-order queue natively (see [`ts_walk`]): nils
/// append `tomb`, `[v l r]` int nodes their printed value and
/// queue their kids; a non-queue/non-vector start or an exotic
/// node hands back the state reached so far.
pub(crate) fn ts_drain(q0: Value, acc0: Value, tomb: &Value) -> TsDrain {
    use crate::coll::as_queue;
    let start = match (as_queue(&q0), &acc0) {
        (Some(q), Value::Vector(acc_v)) => Some((q.clone(), acc_v.clone())),
        _ => None,
    };
    let Some((mut queue, mut acc)) = start else {
        return TsDrain::Seed(q0, acc0);
    };
    #[cfg(test)]
    TSLEVEL_RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // The accumulator grows through the owned `push_back` (never a
    // side buffer plus `from_vec`, whose transient doubles a long
    // level order): the same peak the `conj` chain holds.
    let mut touched = false;
    let seed = |queue: clj_value::QueueValue, acc: clj_value::Vector| {
        TsDrain::Seed(Value::Extension(Arc::new(queue)), Value::Vector(acc))
    };
    while !queue.is_empty() {
        let u = queue.peek();
        if matches!(u, Value::Nil) {
            queue.pop_mut();
            acc = acc.push_back(tomb.clone());
        } else {
            let Value::Vector(uv) = &u else {
                return seed(queue, acc);
            };
            if uv.len() != 3 {
                return seed(queue, acc);
            }
            // `len` is 3: every `get` lands.
            let v = uv.get(0).expect("len checked");
            let l = uv.get(1).expect("len checked");
            let r = uv.get(2).expect("len checked");
            let Value::Int(n) = v else {
                return seed(queue, acc);
            };
            queue.pop_mut();
            queue.push_mut(l);
            queue.push_mut(r);
            acc = acc.push_back(Value::Str(format!("{n}").into()));
        }
        touched = true;
    }
    if touched {
        TsDrain::Done(Value::Vector(acc))
    } else {
        TsDrain::Done(acc0)
    }
}

/// The arity a call with `argc` args runs (an exact fixed arity
/// first, else the variadic one), like the tree evaluator.
fn select(code: &VmCode, argc: usize) -> Option<&CompiledArity> {
    let mut variadic: Option<&CompiledArity> = None;
    for arity in &code.fun.arities {
        if !arity.variadic && arity.fixed == argc {
            return Some(arity);
        }
        if arity.variadic {
            variadic = Some(arity);
        }
    }
    variadic.filter(|a| argc >= a.fixed)
}

fn arity_error(eval: &mut Evaluator, closure: &Closure, argc: usize) -> Signal {
    eval.throw(crate::error::NativeError::arity(&closure.display, argc))
}

/// Apply a VM closure to borrowed args (natives calling back).
pub(crate) fn apply(
    eval: &mut Evaluator,
    closure: &Closure,
    code: &VmCode,
    args: &[Value],
) -> Result<Value, Signal> {
    let Some(arity) = select(code, args.len()) else {
        return Err(arity_error(eval, closure, args.len()));
    };
    let mut regs: SmallVec<[Value; 8]> = SmallVec::new();
    regs.extend(args[..arity.fixed].iter().cloned());
    if arity.variadic {
        regs.push(crate::eval::rest_list(&args[arity.fixed..]));
    }
    run_arity(eval, code, arity, &mut regs)
}

/// Apply a VM closure to owned args, moving them into registers
/// (the VM's own calls; depth-guarded like `apply_closure`).
pub(crate) fn apply_moved(
    eval: &mut Evaluator,
    closure: &Closure,
    code: &VmCode,
    args: &mut SmallVec<[Value; 4]>,
) -> Result<Value, Signal> {
    let Some(arity) = select(code, args.len()) else {
        return Err(arity_error(eval, closure, args.len()));
    };
    let mut regs: SmallVec<[Value; 8]> = SmallVec::new();
    reserve_regs(&mut regs, arity.nregs);
    if arity.variadic {
        let rest: Vec<Value> = args.drain(arity.fixed..).collect();
        move_into(&mut regs, args);
        regs.push(if rest.is_empty() {
            Value::Nil
        } else {
            Value::List(clj_value::List::from_vec(rest))
        });
    } else {
        move_into(&mut regs, args);
    }
    eval.guarded_call(|ev| run_arity(ev, code, arity, &mut regs))
}

/// Make room for `nregs` in a fresh register file. Callers build
/// the file in place (`SmallVec::new()` then this): returning one
/// from a helper — or `with_capacity` — moves the inline buffer by
/// value, a 528-byte copy per call.
#[inline(always)]
fn reserve_regs(regs: &mut SmallVec<[Value; 8]>, nregs: usize) {
    if nregs > regs.inline_size() {
        regs.reserve_exact(nregs);
    }
}

/// Move every arg into the next register (the buffer keeps `nil`s).
#[inline(always)]
fn move_into(regs: &mut SmallVec<[Value; 8]>, args: &mut SmallVec<[Value; 4]>) {
    for v in args.iter_mut() {
        regs.push(std::mem::replace(v, Value::Nil));
    }
}

/// Call a fixed arity over borrowed args (natives calling back:
/// each arg clones straight into its register).
pub(crate) fn call_borrowed(
    ev: &mut Evaluator,
    code: &VmCode,
    arity: &CompiledArity,
    args: &[Value],
) -> Result<Value, Signal> {
    let mut regs: SmallVec<[Value; 8]> = SmallVec::new();
    reserve_regs(&mut regs, arity.nregs);
    for a in args {
        regs.push(clone_value(a));
    }
    ev.guarded_call(|ev| run_arity(ev, code, arity, &mut regs))
}

/// A callee resolved once, for natives that call the same fn per
/// item (`reduce`, `mapv`, …): a VM closure's fixed arity takes its
/// args straight into registers; a native runs its entry directly
/// (an `Int` pair through a tagged arith native computes inline).
pub(crate) enum Prepared<'c> {
    Vm {
        code: &'c VmCode,
        arity: &'c CompiledArity,
    },
    Native(&'c crate::ext::NativeFn),
}

pub(crate) fn vm_call1(
    ev: &mut Evaluator,
    code: &VmCode,
    arity: &CompiledArity,
    a: Value,
) -> Result<Value, Signal> {
    let mut regs: SmallVec<[Value; 8]> = SmallVec::new();
    reserve_regs(&mut regs, arity.nregs);
    regs.push(a);
    ev.guarded_call(|ev| run_arity(ev, code, arity, &mut regs))
}

pub(crate) fn vm_call2(
    ev: &mut Evaluator,
    code: &VmCode,
    arity: &CompiledArity,
    a: Value,
    b: Value,
) -> Result<Value, Signal> {
    let mut regs: SmallVec<[Value; 8]> = SmallVec::new();
    reserve_regs(&mut regs, arity.nregs);
    regs.push(a);
    regs.push(b);
    ev.guarded_call(|ev| run_arity(ev, code, arity, &mut regs))
}

pub(crate) fn reduce_range(
    eval: &mut Evaluator,
    f: &Value,
    acc: &Value,
    start: i64,
    step: i64,
    n: usize,
) -> Option<Value> {
    let (code, arity) = fixed_target(f, 2)?;
    let plan = arity.scalar.as_ref()?;
    let program = plan.program(eval, &code.fun, arity.fixed)?;
    let mut locals = [Value::Nil, Value::Nil];
    let frame = Frame {
        regs: &mut locals,
        up: &code.captured,
        rec: code.recursive_bindings(),
    };
    crate::vm_scalar::run_reduce(eval, &frame, program, acc, start, step, n)
}

pub(crate) fn reduce_reversed_doubles(
    eval: &mut Evaluator,
    f: &Value,
    acc: &Value,
    items: &[f64],
) -> Option<Value> {
    let (code, arity) = fixed_target(f, 2)?;
    let program = arity
        .scalar
        .as_ref()?
        .hot_program(eval, &code.fun, arity.fixed)?;
    let mut locals = [Value::Nil, Value::Nil];
    let frame = Frame {
        regs: &mut locals,
        up: &code.captured,
        rec: code.recursive_bindings(),
    };
    crate::vm_scalar::run_reverse_fold(eval, &frame, program, acc, items)
}

impl<'c> Prepared<'c> {
    /// `callee` prepared for `argc` args: a VM closure without
    /// conveyed bindings with a fixed arity for the count, or a
    /// native (`None`: call generally).
    pub(crate) fn of(callee: &'c Value, argc: usize) -> Option<Self> {
        if let Some((code, arity)) = fixed_target(callee, argc) {
            return Some(Prepared::Vm { code, arity });
        }
        crate::ext::as_native(callee).map(Prepared::Native)
    }

    /// Call with one arg.
    pub(crate) fn call1(&self, ev: &mut Evaluator, a: Value) -> Result<Value, Signal> {
        match self {
            Prepared::Vm { code, arity } => {
                let Some(hooks) = ev.lazy_hooks else {
                    return Err(ev.throw(NativeError::new(
                        ThrowClass::UnsupportedOperationException,
                        "VM closure invocation requires full boot".to_owned(),
                    )));
                };
                (hooks.vm_call1)(ev, code, arity, a)
            }
            Prepared::Native(n) => {
                // A genuine `inc`/`dec` on a long or double runs inline (#271);
                // overflow and every other operand take the native.
                if let Some(v) = fast_arith1(n.fast, &a) {
                    return Ok(v);
                }
                let direct = n.compiled.as_ref().filter(|c| c.fixed == 1);
                if let (Some(c), Some(call)) = (direct, crate::ext::in_place_call()) {
                    return call(ev, c.code, &c.captured, &mut [a]).map_err(|e| ev.throw(e));
                }
                call_native(ev, n, smallvec::smallvec![a])
            }
        }
    }

    /// Call with two args.
    pub(crate) fn call2(&self, ev: &mut Evaluator, a: Value, b: Value) -> Result<Value, Signal> {
        match self {
            Prepared::Vm { code, arity } => {
                let Some(hooks) = ev.lazy_hooks else {
                    return Err(ev.throw(NativeError::new(
                        ThrowClass::UnsupportedOperationException,
                        "VM closure invocation requires full boot".to_owned(),
                    )));
                };
                (hooks.vm_call2)(ev, code, arity, a, b)
            }
            Prepared::Native(n) => {
                if let Some(v) = fast_arith2(n.fast, &a, &b) {
                    return Ok(v);
                }
                let direct = n.compiled.as_ref().filter(|c| c.fixed == 2);
                if let (Some(c), Some(call)) = (direct, crate::ext::in_place_call()) {
                    return call(ev, c.code, &c.captured, &mut [a, b]).map_err(|e| ev.throw(e));
                }
                call_native(ev, n, smallvec::smallvec![a, b])
            }
        }
    }
}

fn fast_arith1(op: FastArith, a: &Value) -> Option<Value> {
    match (op, a) {
        (FastArith::Inc, Value::Int(x)) => x.checked_add(1).map(Value::Int),
        (FastArith::Dec, Value::Int(x)) => x.checked_sub(1).map(Value::Int),
        (FastArith::Inc, Value::Double(x)) => Some(Value::Double(x + 1.0)),
        (FastArith::Dec, Value::Double(x)) => Some(Value::Double(x - 1.0)),
        _ => None,
    }
}

/// Apply one fused `(update coll k f x)` (see
/// `try_update_arith`): the old value through a native arithmetic
/// `f` inline, else the native's own tail (general call plus
/// assoc) on the evaluated values.
fn update_arith_apply(
    ev: &mut Evaluator,
    mut m: Value,
    k: &Value,
    fv: &Value,
    x: Value,
) -> Result<Value, Signal> {
    let old = crate::coll::take_lookup(ev, &mut m, k).map_err(|e| ev.throw(e))?;
    let fast = match (&old, crate::ext::as_native(fv)) {
        (Some(o), Some(n)) => fast_arith2(n.fast, o, &x),
        _ => None,
    };
    let new = match fast {
        Some(v) => v,
        None => {
            let mut cargs: SmallVec<[Value; 4]> = SmallVec::new();
            cargs.push(old.unwrap_or(Value::Nil));
            cargs.push(x);
            ev.call_owned(fv, cargs)?
        }
    };
    crate::coll::assoc3(ev, m, k, new).map_err(|e| ev.throw(e))
}

/// A fused `update-in`'s operands (see `try_update_in_arith`).
struct UpdateInOps {
    coll: Operand,
    keys: Vec<Operand>,
    f: Operand,
    x: Option<Operand>,
}

impl UpdateInOps {
    /// The call's values in its own order: a computed collection
    /// first, a local one last (it may move out; see `upd_native`).
    #[allow(clippy::type_complexity)]
    fn eval(
        &self,
        ev: &mut Evaluator,
        f: &mut Frame<'_>,
    ) -> Result<(Value, SmallVec<[Value; 4]>, Value, Option<Value>), Signal> {
        let computed_first = matches!(self.coll, Operand::Exec(_));
        let mut m = if computed_first {
            self.coll.eval(ev, f)?
        } else {
            Value::Nil
        };
        let mut ks = SmallVec::new();
        for k in &self.keys {
            ks.push(k.eval(ev, f)?);
        }
        let fv = self.f.eval(ev, f)?;
        let x = self.x.as_ref().map(|x| x.eval(ev, f)).transpose()?;
        if !computed_first {
            m = self.coll.eval(ev, f)?;
        }
        Ok((m, ks, fv, x))
    }
}

/// Apply one fused `(update-in coll [k ...] f [x])` (see
/// `try_update_in_arith`): like the native's recursion, each level's
/// child comes out of its owned parent and goes back by `assoc`; the
/// leaf's old value goes through a native arithmetic `f` inline, else
/// the general call.
fn update_in_arith_apply(
    ev: &mut Evaluator,
    mut m: Value,
    ks: &[Value],
    fv: &Value,
    x: Option<Value>,
) -> Result<Value, Signal> {
    let (k, rest) = ks.split_first().expect("a non-empty literal path");
    let old = crate::coll::take_lookup(ev, &mut m, k).map_err(|e| ev.throw(e))?;
    let new = if rest.is_empty() {
        let fast = match (&old, crate::ext::as_native(fv), &x) {
            (Some(o), Some(n), Some(x)) => fast_arith2(n.fast, o, x),
            (Some(o), Some(n), None) => fast_arith1(n.fast, o),
            _ => None,
        };
        match fast {
            Some(v) => v,
            None => {
                let mut cargs: SmallVec<[Value; 4]> = SmallVec::new();
                cargs.push(old.unwrap_or(Value::Nil));
                cargs.extend(x);
                ev.call_owned(fv, cargs)?
            }
        }
    } else {
        update_in_arith_apply(ev, old.unwrap_or(Value::Nil), rest, fv, x)?
    };
    crate::coll::assoc3(ev, m, k, new).map_err(|e| ev.throw(e))
}

fn fast_arith2(op: FastArith, a: &Value, b: &Value) -> Option<Value> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Evaluator::fast_int2(op, *x, *y),
        (Value::Double(x), Value::Double(y)) => Evaluator::fast_double2(op, *x, *y),
        (Value::Double(x), Value::Int(y))
            if matches!(
                op,
                FastArith::Add | FastArith::Sub | FastArith::Mul | FastArith::Div
            ) =>
        {
            Evaluator::fast_double2(op, *x, *y as f64)
        }
        (Value::Int(x), Value::Double(y))
            if matches!(
                op,
                FastArith::Add | FastArith::Sub | FastArith::Mul | FastArith::Div
            ) =>
        {
            Evaluator::fast_double2(op, *x as f64, *y)
        }
        _ => None,
    }
}

/// A native over owned args: the owned entry takes the buffer, the
/// borrow entry borrows it (like `invoke_args`; the native call
/// span is the caller's already).
fn call_native(
    ev: &mut Evaluator,
    n: &crate::ext::NativeFn,
    args: SmallVec<[Value; 4]>,
) -> Result<Value, Signal> {
    n.call_owned(ev, args).map_err(|e| ev.throw(e))
}

/// Run an arity over its loaded params (`regs` grows to the
/// arity's register count), looping on `recur`.
fn run_arity(
    eval: &mut Evaluator,
    code: &VmCode,
    arity: &CompiledArity,
    regs: &mut SmallVec<[Value; 8]>,
) -> Result<Value, Signal> {
    if let Some(result) = scalar_call(eval, code, arity, regs) {
        return Ok(result);
    }
    // A push loop, not `resize` (an out-of-line call per run).
    while regs.len() < arity.nregs {
        regs.push(Value::Nil);
    }
    let mut frame = Frame {
        regs,
        up: &code.captured,
        rec: code.recursive_bindings(),
    };
    let params = arity.fixed + usize::from(arity.variadic);
    loop {
        if let Some(bind) = &arity.bind {
            bind(eval, &mut frame)?;
        }
        match (arity.body)(eval, &mut frame) {
            // The VM's own `recur` wrote the params already (empty
            // values); a tree-evaluated one carries them.
            Err(Signal::Recur(values)) if values.is_empty() => {}
            Err(Signal::Recur(values)) => {
                (0..params).zip(values).for_each(|(r, v)| frame.regs[r] = v);
            }
            other => return other,
        }
    }
}

/// A VM closure's fixed arity for `argc` args (the one [`select`]
/// picks first), when the callee is a VM closure without conveyed
/// bindings.
#[inline]
pub(crate) fn fixed_target(callee: &Value, argc: usize) -> Option<(&VmCode, &CompiledArity)> {
    let closure = crate::ext::as_closure(callee)?;
    let code = closure.vm.as_ref().filter(|_| closure.conveyed.is_none())?;
    let arity = code
        .fun
        .arities
        .iter()
        .find(|a| !a.variadic && a.fixed == argc)?;
    Some((code, arity))
}

/// A destructuring pattern the VM binds inline on its common value
/// shape (#226: the general binder cost ~3K instructions a bind),
/// leaving every other shape to the general binder.
enum Unpack {
    /// Lookups (`{a :a}`, `:keys`/`:strs`/`:syms`, then `:as`) on an
    /// unsorted map: the `get` of each scalar key, in bind order.
    Map { keys: Vec<Value>, whole: bool },
    /// Positions (`[a b]`, then `:as`) on a vector or a map entry:
    /// `nth` with a `nil` default.
    Vec { n: usize, whole: bool },
}

/// The inline binding for `pat`, when it has one: only symbol locals,
/// no `:or`/required keys/1.13 outlets/`&`, scalar lookup keys.
fn inline_unpack(pat: &Pattern) -> Option<Unpack> {
    match pat {
        Pattern::Map(m) => inline_map(m).map(|keys| Unpack::Map {
            keys,
            whole: m.as_sym.is_some(),
        }),
        Pattern::Vec(v)
            if v.rest.is_none() && v.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) =>
        {
            Some(Unpack::Vec {
                n: v.fixed.len(),
                whole: v.as_sym.is_some(),
            })
        }
        _ => None,
    }
}

/// A plain map pattern's lookup keys in bind order (`None` for
/// anything the inline binding does not cover).
fn inline_map(m: &crate::expr::MapPattern) -> Option<Vec<Value>> {
    let outlets = [&m.select, &m.all, &m.excess, &m.missing];
    if !m.or.is_empty() || !m.extra_keys.is_empty() || outlets.iter().any(|o| o.is_some()) {
        return None;
    }
    let entries = m
        .entries
        .iter()
        .map(|(local, key, _, req)| (matches!(local, Pattern::Symbol(_)) && !req).then_some(key));
    let keys = m.keys.iter().map(|k| (!k.required).then_some(&k.key));
    let keys: Option<Vec<Value>> = entries.chain(keys).map(|k| k.cloned()).collect();
    keys.filter(|ks| ks.iter().all(crate::vm_intrinsics::is_scalar_key))
}

/// Bind `v` through `u` into `regs` (`false`, binding nothing, when
/// `v`'s shape needs the general binder).
fn unpack_inline(u: &Unpack, v: &Value, regs: &[usize], f: &mut Frame<'_>) -> bool {
    let n = match (u, v) {
        (Unpack::Map { keys, .. }, Value::Map(m)) if !m.is_sorted() => {
            for (r, k) in regs.iter().zip(keys) {
                f.regs[*r] = m.get(k).cloned().unwrap_or(Value::Nil);
            }
            keys.len()
        }
        (Unpack::Vec { n, .. }, Value::Vector(x)) => {
            for (i, r) in regs.iter().take(*n).enumerate() {
                f.regs[*r] = x.get(i).unwrap_or(Value::Nil);
            }
            *n
        }
        (Unpack::Vec { n, .. }, Value::MapEntry { key, val, .. }) => {
            let items = [&**key, &**val];
            for (i, r) in regs.iter().take(*n).enumerate() {
                f.regs[*r] = items.get(i).map_or(Value::Nil, |x| (*x).clone());
            }
            *n
        }
        _ => return false,
    };
    if let (Unpack::Map { whole: true, .. } | Unpack::Vec { whole: true, .. }, Some(r)) =
        (u, regs.get(n))
    {
        f.regs[*r] = v.clone();
    }
    true
}

/// Call a fixed arity: each arg evaluates straight into the
/// callee's next register (depth-guarded like `apply_moved`).
fn call_fixed(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &VmCode,
    arity: &CompiledArity,
    args: &[Operand],
) -> Result<Value, Signal> {
    let mut regs: SmallVec<[Value; 8]> = SmallVec::new();
    reserve_regs(&mut regs, arity.nregs);
    for a in args {
        regs.push(a.eval(ev, f)?);
    }
    ev.guarded_call(|ev| run_arity(ev, code, arity, &mut regs))
}

/// Invoke an evaluated callee with owned args: VM closures (without
/// conveyed bindings) take them by move, everything else goes the
/// general road.
fn call_value(
    ev: &mut Evaluator,
    callee: &Value,
    args: &mut SmallVec<[Value; 4]>,
    span: Span,
) -> Result<Value, Signal> {
    if let Some(closure) = crate::ext::as_closure(callee) {
        if let (Some(code), None) = (&closure.vm, &closure.conveyed) {
            return apply_moved(ev, closure, code, args);
        }
    }
    if let Some(v) = invoke_lookup(callee, args) {
        return Ok(v);
    }
    ev.invoke_args(callee, std::mem::take(args), span)
}

/// `(m k)`, `(m k nf)`, `(:k m)`, `(:k m nf)`, `(v i)`, `(s k)`, and
/// `(s k nf)` inline (`None` leaves whatever the inline lookup does
/// not cover — other shapes, arities and their errors — to the
/// general invoke).
pub(crate) fn invoke_lookup(callee: &Value, args: &[Value]) -> Option<Value> {
    use crate::vm_intrinsics::get_of;
    match (callee, args) {
        (Value::Map(_) | Value::Set(_), [k]) => get_of(callee, k, None),
        (Value::Map(_) | Value::Set(_), [k, nf]) => get_of(callee, k, Some(nf)),
        (Value::Keyword(_), [m]) => get_of(m, callee, None),
        (Value::Keyword(_), [m, nf]) => get_of(m, callee, Some(nf)),
        (Value::Vector(v), [Value::Int(n)]) => usize::try_from(*n).ok().and_then(|i| v.get(i)),
        _ => None,
    }
}

/// A fresh VM closure value over `fun`.
fn make_closure(
    eval: &mut Evaluator,
    fun: &Arc<CompiledFun>,
    captured: Arc<[Value]>,
    rec: Option<Arc<OnceLock<Box<[Value]>>>>,
) -> Value {
    closure_value(eval.next_id(), fun, captured, rec)
}

/// A VM closure value with identity `id` (`lazy-seq` bodies take 0:
/// they never reach user code, so they skip the shared counter).
fn closure_value(
    id: u64,
    fun: &Arc<CompiledFun>,
    captured: Arc<[Value]>,
    rec: Option<Arc<OnceLock<Box<[Value]>>>>,
) -> Value {
    Value::Extension(Arc::new(Closure {
        id,
        display: Arc::clone(&fun.display),
        arities: Arc::clone(&fun.source),
        env: Env::new(),
        meta: None,
        conveyed: None,
        vm: Some(VmCode {
            fun: Arc::clone(fun),
            captured,
            rec,
        }),
    }))
}

/// The capture list's current values.
fn capture(frame: &Frame<'_>, locs: &[(usize, Loc)]) -> Arc<[Value]> {
    locs.iter()
        .map(|(_, loc)| frame.get(*loc).clone())
        .collect()
}

/// One fn's compile scope. Lexical indexes below `base` are outer
/// locals (the `letfn` group's names, else captures); `locals` maps
/// the rest (minus `base`) to registers.
struct Scope {
    base: usize,
    locals: Vec<usize>,
    next: usize,
    nregs: usize,
    captures: Vec<(usize, Loc)>,
    rec: Vec<usize>,
    /// The innermost `loop`/arity's raw registers (`recur` targets).
    recur: Arc<[usize]>,
    /// The body's last-use reads (see `vm_live`): those move their
    /// register's value out instead of cloning it.
    last: crate::vm_live::LastUses,
    /// Registers an inlined body shares with its caller's locals
    /// (see [`Compiler::compile_inline`]): never moved out.
    shared: Vec<usize>,
}

impl Scope {
    fn new(base: usize, rec: Vec<usize>) -> Self {
        Self {
            base,
            locals: Vec::new(),
            next: 0,
            nregs: 0,
            captures: Vec::new(),
            rec,
            recur: Arc::from([]),
            last: crate::vm_live::LastUses::default(),
            shared: Vec::new(),
        }
    }
}

/// How an inlined call passes one arg (see [`Compiler::compile_inline`]).
enum Param {
    /// The body reads the caller's register in place.
    Share(usize),
    /// Evaluated into the param's own register.
    Bind,
    /// Unread by the body, and free of effects: not evaluated.
    Skip,
}

/// A scope position to restore after a binding form.
#[derive(Clone, Copy)]
struct Mark {
    locals: usize,
    next: usize,
}

struct Compiler {
    scopes: Vec<Scope>,
    /// Inside an inlined loop body (nested closures must clone
    /// captures: moves would drain frozen regs for later items).
    in_inline_body: bool,
}

/// A `loop`'s scalar program (see [`crate::vm_scalar`]), compiled
/// only once the loop is hot: [`HOT`] boxed `recur`s over its
/// entries, or as many entries as the tier's trip rule judges (whose
/// boxed history may turn the program down uncompiled), or its first
/// entry under `Evaluator::set_eager_tier`. Most loops never get
/// there (load-time and short ones) and skip the compile. Until then
/// this keeps what the compile reads from the loop's scope.
struct LazyScalar {
    body: Arc<[Expr]>,
    /// The scope's first own lexical index; the registers of its
    /// locals visible in the body (the loop's own last); its `letfn`
    /// names; the lexical indexes of its captures as of the body.
    scope_base: usize,
    regs: Box<[usize]>,
    rec: Box<[usize]>,
    captures: Box<[usize]>,
    /// The boxed history while the program is not compiled: entries
    /// run whole, and their iterations (`recur`s; the one that would
    /// reach [`HOT`] compiles instead).
    entries: AtomicU32,
    heat: AtomicU32,
    prog: OnceLock<Option<Box<crate::vm_scalar::ScalarLoop>>>,
}

/// Boxed `recur`s a loop runs, over all its entries, before its
/// scalar program compiles (the rest of that entry runs on it).
const HOT: u32 = 64;

impl LazyScalar {
    /// An outer local's place as of the body (`None`: one the body
    /// never read, which the compile cannot ask for).
    fn loc(&self, idx: usize) -> Option<Loc> {
        scalar_loc(self.scope_base, &self.regs, &self.rec, &self.captures, idx)
    }

    /// The program, compiled on the first ask.
    fn program(&self, ev: &Evaluator, targets: &[usize]) -> Option<&crate::vm_scalar::ScalarLoop> {
        let compile = || {
            let mut host = LateHost {
                scope_base: self.scope_base,
                locate: |idx| self.loc(idx),
                roots: &ev.registry,
                lost: false,
            };
            let base = self.scope_base + self.regs.len();
            let entries = self.entries.load(Ordering::Relaxed);
            let trips = entries.saturating_add(self.heat.load(Ordering::Relaxed));
            let history = (entries, trips);
            let prog = crate::vm_scalar::compile(&mut host, &self.body, targets, base, history);
            debug_assert!(
                !host.lost,
                "a loop body read a local its scope never placed"
            );
            prog.filter(|_| !host.lost).map(Box::new)
        };
        self.prog.get_or_init(compile).as_deref()
    }
}

fn scalar_loc(
    base: usize,
    regs: &[usize],
    rec: &[usize],
    captures: &[usize],
    idx: usize,
) -> Option<Loc> {
    match idx.checked_sub(base) {
        Some(i) => regs.get(i).map(|r| Loc::Reg(*r)),
        None => rec
            .iter()
            .position(|i| *i == idx)
            .map(Loc::Rec)
            .or_else(|| captures.iter().position(|i| *i == idx).map(Loc::Up)),
    }
}

fn scalar_call(
    eval: &mut Evaluator,
    code: &VmCode,
    arity: &CompiledArity,
    regs: &mut [Value],
) -> Option<Value> {
    let program = arity
        .scalar
        .as_ref()?
        .hot_program(eval, &code.fun, arity.fixed)?;
    let frame = Frame {
        regs,
        up: &code.captured,
        rec: code.recursive_bindings(),
    };
    crate::vm_scalar::run_scalar_call(eval, &frame, program)
}

impl ScalarArity {
    fn hot_program(
        &self,
        eval: &Evaluator,
        fun: &CompiledFun,
        argc: usize,
    ) -> Option<&crate::vm_scalar::ScalarFunction> {
        match self.program.get() {
            Some(program) => program.as_deref(),
            None if self.calls.fetch_add(1, Ordering::Relaxed) >= HOT => {
                self.program(eval, fun, argc)
            }
            None => None,
        }
    }

    fn program(
        &self,
        ev: &Evaluator,
        fun: &CompiledFun,
        argc: usize,
    ) -> Option<&crate::vm_scalar::ScalarFunction> {
        self.program
            .get_or_init(|| {
                compile_scalar_body(ev, fun, argc, &fun.source[self.arity].body).map(Box::new)
            })
            .as_deref()
    }
}

fn compile_scalar_body(
    ev: &Evaluator,
    fun: &CompiledFun,
    argc: usize,
    body: &[Expr],
) -> Option<crate::vm_scalar::ScalarFunction> {
    let scope = fun.scalar_scope.as_ref()?;
    let regs: SmallVec<[usize; 8]> = (0..argc).collect();
    let mut host = LateHost {
        scope_base: fun.base,
        locate: |idx| scalar_loc(fun.base, &regs, &scope.rec, &scope.captures, idx),
        roots: &ev.registry,
        lost: false,
    };
    crate::vm_scalar::compile_scalar_function(&mut host, body, fun.base + argc, &regs)
        .filter(|_| !host.lost)
}

/// An integer or integer vector key that can be computed without
/// effectful calls. Each read still validates its sites.
pub(crate) struct SortProjection<'a> {
    code: &'a VmCode,
    fields: Vec<crate::vm_scalar::ScalarFunction>,
}

impl<'a> SortProjection<'a> {
    pub(crate) fn compile(ev: &Evaluator, key: &'a Value) -> Option<Self> {
        let (code, arity) = fixed_target(key, 1)?;
        let plan = arity.scalar.as_ref()?;
        let [body] = code.fun.source[plan.arity].body.as_slice() else {
            return None;
        };
        let fields = match body {
            Expr::VecLit(fields, None) if (2..=4).contains(&fields.len()) => fields.as_slice(),
            Expr::VecLit(..) => return None,
            scalar => std::slice::from_ref(scalar),
        };
        let fields = fields
            .iter()
            .map(|field| compile_scalar_body(ev, &code.fun, 1, std::slice::from_ref(field)))
            .collect::<Option<Vec<_>>>()?;
        Some(Self { code, fields })
    }

    pub(crate) fn is_scalar(&self) -> bool {
        self.fields.len() == 1
    }

    pub(crate) fn key<const N: usize>(&self, ev: &mut Evaluator, item: &Value) -> Option<[i64; N]> {
        debug_assert!(self.fields.len() <= N);
        let mut regs = [item.clone()];
        let frame = Frame {
            regs: &mut regs,
            up: &self.code.captured,
            rec: self.code.recursive_bindings(),
        };
        let mut result = [0; N];
        for (out, field) in result.iter_mut().zip(&self.fields) {
            let Value::Int(value) = crate::vm_scalar::run_scalar_value(ev, &frame, field)? else {
                return None;
            };
            *out = value;
        }
        Some(result)
    }
}

/// The scalar compile's view of a hot loop's scope (its snapshot
/// in [`LazyScalar`]) and of the var roots now.
struct LateHost<'a, F> {
    scope_base: usize,
    locate: F,
    roots: &'a SharedRegistry,
    /// Whether the compile asked for a local the snapshot lacks (its
    /// program is dropped).
    lost: bool,
}

impl<F: Fn(usize) -> Option<Loc>> crate::vm_scalar::Host for LateHost<'_, F> {
    fn resolve_local(&mut self, idx: usize) -> Loc {
        let loc = (self.locate)(idx);
        self.lost |= loc.is_none();
        loc.unwrap_or(Loc::Reg(usize::MAX))
    }

    fn reads(&self, expr: &Expr, g: usize) -> bool {
        crate::vm_live::may_read(expr, self.scope_base, g + 1, g)
    }

    fn site(&self, call: &DirectCall) -> crate::vm_ops::Site {
        crate::vm_ops::Site::new(site_of(call))
    }

    fn owned_vectors(&self) -> bool {
        true
    }

    fn callee(&self, var: &Var, argc: usize) -> Option<crate::vm_scalar::Callee> {
        inline_callee(&self.roots.root_or_unbound(var.id, &var.sym), argc)
    }
}

/// The arity a call with `argc` args runs on `root` when its body
/// may inline (see [`crate::vm_scalar::Callee`]): a VM closure
/// without conveyed bindings whose fixed arity for the count binds
/// symbols only — the arity [`fixed_target`] would run.
fn inline_callee(root: &Value, argc: usize) -> Option<crate::vm_scalar::Callee> {
    let Value::Extension(expect) = root else {
        return None;
    };
    let closure = crate::ext::as_closure(root)?;
    let code = closure.vm.as_ref().filter(|_| closure.conveyed.is_none())?;
    let fun = &code.fun;
    crate::vm_scalar::callee_for_arities(fun.base, &fun.source, argc, Some(Arc::clone(expect)))
}

/// A memoized recursion's probe verdict: a cached hit, a miss
/// with its key, or a fallback to the ordinary body.
enum MemoProbe {
    Hit(Value),
    Miss(Box<SmallVec<[Value; 8]>>),
    Ordinary,
}

/// A memoized recursion's ordinary body (see [`try_memo_rec`]).
fn memo_ordinary(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    bind: &Option<Exec>,
    body: &Exec,
) -> Result<Value, Signal> {
    if let Some(b) = bind {
        b(ev, f)?;
    }
    body(ev, f)
}

/// Probe a memoized recursion (see [`try_memo_rec`]): disabled,
/// rebound, transient, or contended calls stay ordinary; a stable
/// root over this closure's own code hits or misses by params.
#[allow(clippy::too_many_arguments)]
fn memo_rec_probe(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    sites: &[crate::vm_ops::Site],
    var: &Var,
    source: &Arc<[Arity]>,
    memo: &Mutex<MemoRecTable>,
    disabled: &AtomicBool,
    nargs: usize,
) -> MemoProbe {
    if disabled.load(Ordering::Relaxed) {
        return MemoProbe::Ordinary;
    }
    if !sites_ok(sites, ev) {
        let mut m = memo.lock().unwrap_or_else(|e| e.into_inner());
        m.map.clear();
        m.code = None;
        return MemoProbe::Ordinary;
    }
    let root = ev.deref_var_cached(var.id, &var.sym);
    // The shape pins one repeated global; only memoize when it
    // holds this closure (true self-recursion). A helper (two
    // calls, never self) must stay ordinary: memoizing would
    // cache another fn's answers — and wrong ones when it reads
    // mutable state.
    let is_self = crate::ext::as_closure(&root)
        .map(|c| Arc::ptr_eq(&c.arities, source))
        .unwrap_or(false);
    if !is_self {
        return MemoProbe::Ordinary;
    }
    let code = crate::ext::as_closure(&root).map(|c| Arc::clone(&c.arities));
    let mut key: SmallVec<[Value; 8]> = SmallVec::new();
    for v in f.regs.iter().take(nargs) {
        if !memo_keyable(v) {
            return MemoProbe::Ordinary;
        }
        key.push(v.clone());
    }
    let mut m = memo.lock().unwrap_or_else(|e| e.into_inner());
    // `code` is Some (non-closures returned above), so only the
    // all-Some arm can compare.
    let same = match (&m.code, &code) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    };
    if !same {
        m.map.clear();
        m.code = code;
    }
    if let Some(hit) = m.map.get(key.as_slice()) {
        MemoProbe::Hit(hit.clone())
    } else {
        MemoProbe::Miss(Box::new(key))
    }
}

/// Whether a memoized recursion may key a call on `v`: a scalar
/// that hashes in constant time (a string up to 64 bytes). Any
/// other arg (a collection, a transient, a big number) keeps the
/// call ordinary: hashing it on every call can cost more than the
/// recursion saves, as in a fn that threads a whole tree through
/// its calls.
pub(crate) fn memo_keyable(v: &Value) -> bool {
    match v {
        Value::Nil
        | Value::Bool(_)
        | Value::Int(_)
        | Value::Double(_)
        | Value::Char(_)
        | Value::Keyword(_) => true,
        Value::Str(s) => s.len() <= 64,
        _ => false,
    }
}

/// Run a memoized recursion's miss (see [`try_memo_rec`]): the
/// ordinary body answers; the outermost miss exit evicts memoized
/// lazy seqs (their forced chunks would otherwise pin a second
/// copy of every realized item past the caller's streaming walk,
/// which frees as it advances only when it solely owns the head)
/// while strict values stay cached across calls.
#[allow(clippy::too_many_arguments)]
fn memo_rec_miss(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    memo: &Mutex<MemoRecTable>,
    depth: &AtomicU64,
    disabled: &AtomicBool,
    bind: &Option<Exec>,
    body: &Exec,
    key: SmallVec<[Value; 8]>,
) -> Result<Value, Signal> {
    depth.fetch_add(1, Ordering::Relaxed);
    let out = memo_ordinary(ev, f, bind, body);
    let outermost = depth.fetch_sub(1, Ordering::Relaxed) == 1;
    memo_store(memo, outermost, disabled, key, out)
}

/// Record a memoized miss's answer (see [`memo_rec_miss`]): the
/// outermost miss exit evicts memoized lazy seqs instead (their
/// forced chunks would otherwise pin a second copy of every
/// realized item past the caller's streaming walk, which frees as
/// it advances only when it solely owns the head) while strict
/// values stay cached across calls; a full table disables the memo.
pub(crate) fn memo_store(
    memo: &Mutex<MemoRecTable>,
    outermost: bool,
    disabled: &AtomicBool,
    key: SmallVec<[Value; 8]>,
    out: Result<Value, Signal>,
) -> Result<Value, Signal> {
    if outermost {
        // Evicting is always sound (later calls just miss and
        // recompute), including under concurrent interleavings.
        let mut m = memo.lock().unwrap_or_else(|e| e.into_inner());
        m.map.retain(|_, v| crate::lazy::as_pending(v).is_none());
        drop(m);
        return out;
    }
    let out = out?;
    let mut m = memo.lock().unwrap_or_else(|e| e.into_inner());
    if m.map.len() >= 4096 {
        disabled.store(true, Ordering::Relaxed);
    } else {
        m.map.insert(key.into_vec(), out.clone());
    }
    Ok(out)
}

/// A foldable reduce-map (see `try_reduce_fold_map`):
/// `(reduce f [init] (map g coll))` with a global/local `f`
/// and an inlineable one-arg anonymous `g`. Returns `f`, the
/// init, the mapped coll, the map call, the element pattern,
/// and the `g` body.
#[allow(clippy::type_complexity)]
fn reduce_fold_map_shape(
    call: &DirectCall,
) -> Option<(&Expr, Option<&Expr>, &Expr, &DirectCall, &Pattern, &[Expr])> {
    let (args, Some("reduce")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
        return None;
    };
    let (f, init, mapform) = match args {
        [f, init, mapform] => (f, Some(init), mapform),
        [f, mapform] => (f, None, mapform),
        _ => return None,
    };
    if !matches!(f, Expr::Global(_) | Expr::Local(_)) {
        return None;
    }
    let Expr::DirectNative(map) = mapform else {
        return None;
    };
    if crate::vm_ops::core_name(map) != Some("map") {
        return None;
    }
    let [mapfn, mapcoll] = map.args.as_slice() else {
        return None;
    };
    let arity = fn_arity_shape(mapfn)?;
    let [elem_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let (inlineable, _) = mapv_inlineable_strict(&arity.body);
    if !inlineable {
        return None;
    }
    Some((f, init, mapcoll, map, elem_pat, &arity.body))
}

/// One `try_reduce_fold_map` item: bind it, run the mapped
/// body, and fold the output into the accumulator (a `reduced`
/// output stops the walk with the unwrapped value).
#[allow(clippy::too_many_arguments)]
fn reduce_fold_item(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    head: &Value,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    prep: &Prepared<'_>,
    acc: &mut Option<Value>,
) -> Result<crate::seqs::Walk, crate::error::NativeError> {
    use crate::ns::signal_to_native;
    use crate::seqs::Walk;
    set_reg(&mut f.regs[raw], head.clone());
    if let Some(bind) = bind {
        bind(ev, f).map_err(signal_to_native)?;
    }
    let mut out = Value::Nil;
    for step in body.iter() {
        out = step(ev, f).map_err(signal_to_native)?;
    }
    match acc.take() {
        Some(taken) => {
            let stepped = prep.call2(ev, taken, out).map_err(signal_to_native)?;
            if let Some(unwrapped) = crate::core::as_reduced(&stepped) {
                *acc = Some(unwrapped.clone());
                return Ok(Walk::Stop);
            }
            *acc = Some(stepped);
        }
        None => *acc = Some(out),
    }
    Ok(Walk::Continue)
}

/// One `try_reduce_fold_map` fold: the mapped walk with the
/// prepared step, or `f` itself on an empty two-arg walk (like
/// the native).
#[allow(clippy::too_many_arguments)]
fn reduce_fold_walk(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    cur: Value,
    acc_val: Option<Value>,
    raw: usize,
    bind: &Option<Exec>,
    body: &[Exec],
    prep: &Prepared<'_>,
    add_val: &Value,
) -> Result<Value, Signal> {
    use crate::seqs::walk_seq;
    ev.with_native_span(span, |ev| {
        let mut acc = acc_val;
        walk_seq(ev, cur, |ev, head| {
            reduce_fold_item(ev, f, head, raw, bind, body, prep, &mut acc)
        })
        .map_err(|e| ev.throw(e))?;
        match acc {
            Some(v) => Ok(v),
            // Empty two-arg walk: call `f`, like the native.
            None => crate::seqs::call_checked(ev, add_val, &[]).map_err(|e| ev.throw(e)),
        }
    })
}

impl Compiler {
    fn scope(&mut self) -> &mut Scope {
        self.scopes.last_mut().expect("a scope is always open")
    }

    /// The lexical locals visible here (outer ones included).
    fn visible(&self) -> usize {
        let s = self.scopes.last().expect("a scope is always open");
        s.base + s.locals.len()
    }

    fn alloc(&mut self) -> usize {
        let s = self.scope();
        let r = s.next;
        s.next += 1;
        s.nregs = s.nregs.max(s.next);
        r
    }

    /// Allocate a register for the next lexical local.
    fn push_local(&mut self) -> usize {
        let r = self.alloc();
        self.scope().locals.push(r);
        r
    }

    fn mark(&mut self) -> Mark {
        let s = self.scope();
        Mark {
            locals: s.locals.len(),
            next: s.next,
        }
    }

    fn reset(&mut self, mark: Mark) {
        let s = self.scope();
        s.locals.truncate(mark.locals);
        s.next = mark.next;
    }

    /// Whether `expr` (a local read) is its register's last use.
    fn is_last(&self, expr: &Expr) -> bool {
        let s = self.scopes.last().expect("a scope is always open");
        s.last.contains(expr)
    }

    /// Whether a read of `loc` at `expr` moves the value out: a last
    /// use of a register the scope owns (not one an inlined body
    /// shares with its caller).
    fn moves(&self, expr: &Expr, loc: Loc) -> bool {
        let s = self.scopes.last().expect("a scope is always open");
        matches!(loc, Loc::Reg(r) if !s.shared.contains(&r)) && s.last.contains(expr)
    }

    fn resolve(&mut self, old: usize) -> Loc {
        self.resolve_at(self.scopes.len() - 1, old)
    }

    /// A lexical index's location in scope `depth`, capturing it
    /// through every fn between its home and here.
    fn resolve_at(&mut self, depth: usize, old: usize) -> Loc {
        let s = &self.scopes[depth];
        if old >= s.base {
            return Loc::Reg(s.locals[old - s.base]);
        }
        if let Some(j) = s.rec.iter().position(|i| *i == old) {
            return Loc::Rec(j);
        }
        if let Some(u) = s.captures.iter().position(|(i, _)| *i == old) {
            return Loc::Up(u);
        }
        let parent = self.resolve_at(depth - 1, old);
        let s = &mut self.scopes[depth];
        s.captures.push((old, parent));
        Loc::Up(s.captures.len() - 1)
    }

    fn compile(&mut self, expr: &Expr) -> Exec {
        match expr {
            Expr::Literal(v) | Expr::Quote(v) => konst(v.clone()),
            Expr::VarRef(var) => konst(Value::Var(var.clone())),
            Expr::Local(idx) => match self.resolve(*idx) {
                Loc::Reg(r) if self.moves(expr, Loc::Reg(r)) => take_local(r),
                loc => local(loc),
            },
            Expr::Global(var) => global(var.clone()),
            Expr::If { test, then, els } => self.compile_if(test, then, els),
            Expr::Do(body) => self.compile_body(body),
            Expr::Invoke { head, args, span } => self.compile_invoke(head, args, *span),
            Expr::DirectNative(call) => self.compile_direct(call),
            _ => self.compile_binding_form(expr),
        }
    }

    /// The binding and closure forms (split from [`compile`] for the
    /// complexity budget).
    fn compile_binding_form(&mut self, expr: &Expr) -> Exec {
        match expr {
            Expr::InlineCall(inlined) => self.compile_inline(inlined),
            Expr::Let { bindings, body } => self.compile_let(bindings, body),
            Expr::Loop { bindings, body } => self.compile_loop(bindings, body),
            Expr::Recur(args) => self.compile_recur(args),
            Expr::Fn(fun) => self.compile_fn(expr, fun),
            Expr::LetFn { fns, body } => self.compile_letfn(fns, body),
            Expr::LazySeqStar { body } => self.compile_lazy_seq(body),
            Expr::DelayStar { display, body } => self.compile_delay(display, body),
            Expr::Try {
                body,
                catches,
                finally_body,
            } => self.compile_try(body, catches, finally_body),
            _ => self.compile_data_form(expr),
        }
    }

    /// Literals, `throw`, `def` (split from [`compile`] for the
    /// complexity budget).
    fn compile_data_form(&mut self, expr: &Expr) -> Exec {
        match expr {
            Expr::VecLit(elems, meta) => self.compile_vec(elems, meta.clone()),
            Expr::MapLit(pairs, meta) => self.compile_map(pairs, meta.clone()),
            Expr::SetLit(elems, meta) => self.compile_set(elems, meta.clone()),
            Expr::Throw(inner) => {
                let inner = self.compile(inner);
                Box::new(move |ev, f| {
                    let v = inner(ev, f)?;
                    Err(ev.throw_value(v))
                })
            }
            Expr::Def {
                sym,
                doc,
                init,
                meta,
                span,
            } => self.compile_def(sym, doc.clone(), init.as_deref(), meta.as_deref(), *span),
            Expr::CaseStar {
                expr,
                shift,
                mask,
                default,
                cases,
                skip,
                test,
            } => {
                let shape = CaseShape {
                    shift: *shift,
                    mask: *mask,
                    skip: skip.clone(),
                    test: *test,
                };
                self.compile_case(expr, default, cases, shape)
            }
            Expr::Assert {
                test,
                message,
                form,
            } => self.compile_assert(test, message.as_deref(), form),
            Expr::NewThrowable { class, message } => {
                let (class, message) = (*class, Arc::<str>::from(message.as_str()));
                Box::new(move |ev, _| Ok(new_throwable(ev, class, &message)))
            }
            _ => self.escape(expr),
        }
    }

    /// Run `expr` on the tree evaluator over a fresh frame holding
    /// every visible local at its lexical index.
    fn escape(&mut self, expr: &Expr) -> Exec {
        let locs = self.visible_locs();
        let expr = expr.clone();
        Box::new(move |ev, f| {
            let env = frame_env(f, &locs);
            ev.eval(&expr, &env)
        })
    }

    /// Every visible local's location, in lexical order (what a
    /// tree-evaluator frame at this point holds).
    fn visible_locs(&mut self) -> Vec<Loc> {
        (0..self.visible()).map(|i| self.resolve(i)).collect()
    }

    fn compile_all(&mut self, exprs: &[Expr]) -> Vec<Exec> {
        exprs.iter().map(|e| self.compile(e)).collect()
    }

    /// A form whose value is discarded: identical to
    /// [`compile`](Self::compile) except that a transient
    /// mutator compiles to its effect code (no transient clone
    /// built just to drop).
    fn compile_effect(&mut self, expr: &Expr) -> Exec {
        if let Expr::DirectNative(call) = expr {
            if let Some(code) = self.try_assoc_conj(call, true) {
                return code;
            }
            if let Some(ctor) = crate::vm_ops::effect_ctor(call) {
                let ops = self.in_place_operands(call);
                return ctor.code(site_of(call), ops);
            }
        }
        self.compile(expr)
    }

    /// The fused transient update `(assoc! t k (conj (nth t k) x))`
    /// (see [`crate::vm_ops::assoc_conj_code`]): `t` one local in
    /// both places, `k` the same local or `Int` literal in both, and
    /// `x` a local, literal, or metadata-free vector literal of
    /// those. The call's ordinary code compiles first (the same
    /// registers and last-use moves) and runs on every miss.
    fn try_assoc_conj(&mut self, call: &DirectCall, effect: bool) -> Option<Exec> {
        let (t, k, x, conj, nth) = assoc_conj_shape(call)?;
        let generic = match crate::vm_ops::effect_ctor(call) {
            Some(ctor) if effect => {
                let ops = self.in_place_operands(call);
                ctor.code(site_of(call), ops)
            }
            _ => self.compile_direct_plain(call),
        };
        let srcs = (self.in_place(t), self.in_place(k), self.pure_src(x));
        let (Some(t), Some(k), Some(x)) = srcs else {
            return Some(generic);
        };
        let sites = [call, conj, nth].map(|c| crate::vm_ops::Site::new(site_of(c)));
        Some(crate::vm_ops::assoc_conj_code(
            sites, t, k, x, effect, generic,
        ))
    }

    /// A local (not a `letfn` member) or literal, read in place.
    fn in_place(&mut self, e: &Expr) -> Option<crate::vm_ops::InPlace> {
        use crate::vm_ops::InPlace;
        match e {
            Expr::Literal(v) => Some(InPlace::Kst(v.clone())),
            Expr::Local(idx) => match self.resolve(*idx) {
                Loc::Reg(r) => Some(InPlace::Reg(r)),
                Loc::Up(u) => Some(InPlace::Up(u)),
                Loc::Rec(_) => None,
            },
            _ => None,
        }
    }

    /// The fused update's appended operand (see [`Self::try_assoc_conj`]).
    fn pure_src(&mut self, e: &Expr) -> Option<crate::vm_ops::PureSrc> {
        use crate::vm_ops::PureSrc;
        match e {
            Expr::VecLit(items, None) if !items.is_empty() => items
                .iter()
                .map(|i| self.in_place(i))
                .collect::<Option<Vec<_>>>()
                .map(|v| PureSrc::Vec(v.into())),
            other => self.in_place(other).map(PureSrc::One),
        }
    }

    fn compile_body(&mut self, body: &[Expr]) -> Exec {
        let mut execs: Vec<Exec> = match body.split_last() {
            None => Vec::new(),
            Some((last, rest)) => {
                let mut execs: Vec<Exec> = rest.iter().map(|e| self.compile_effect(e)).collect();
                execs.push(self.compile(last));
                execs
            }
        };
        match execs.len() {
            0 => konst(Value::Nil),
            1 => execs.pop().expect("one form"),
            _ => {
                let last = execs.pop().expect("a last form");
                Box::new(move |ev, f| {
                    for e in &execs {
                        e(ev, f)?;
                    }
                    last(ev, f)
                })
            }
        }
    }

    fn compile_if(&mut self, test: &Expr, then: &Expr, els: &Expr) -> Exec {
        if let Some(code) = self.try_cond_dispatch(test, then, els) {
            return code;
        }
        self.compile_if_plain(test, then, els)
    }

    fn compile_if_plain(&mut self, test: &Expr, then: &Expr, els: &Expr) -> Exec {
        let test = self.compile_test(test);
        let then = self.compile(then);
        let els = self.compile(els);
        Box::new(move |ev, f| {
            if test(ev, f)? {
                then(ev, f)
            } else {
                els(ev, f)
            }
        })
    }

    /// Fuse a chain of `(= local "lit")` tests over one local (a
    /// `cond` dispatch) into one guarded read plus ordered literal
    /// compares (see [`crate::vm_ops::cond_dispatch_code`]). The
    /// first non-matching test (or a non-`if` tail) compiles
    /// generically as the rest. The generic fallback re-chains the
    /// already-compiled tests, bodies and rest (shared, not
    /// recompiled): recompiling the chain would re-enter
    /// `compile_if` on every suffix and fuse each one again,
    /// a quadratic compile blowup on long dispatches.
    fn try_cond_dispatch(&mut self, test: &Expr, then: &Expr, els: &Expr) -> Option<Exec> {
        let (first, idx, source, _) = cond_dispatch_head(test)?;
        let local = self.in_place(source)?;
        let site = crate::vm_ops::Site::new(site_of(first));
        let mut arms: Vec<(Arc<str>, Arc<Exec>)> = Vec::new();
        let mut tests: Vec<Test> = Vec::new();
        let mut cur = (test, then, els);
        let rest = Arc::new(loop {
            let (t, th, el) = cur;
            let Some((_, i, _, lit)) = cond_dispatch_head(t) else {
                break self.compile_if(t, th, el);
            };
            if i != idx {
                break self.compile_if(t, th, el);
            }
            tests.push(self.compile_test(t));
            arms.push((Arc::clone(lit), Arc::new(self.compile(th))));
            match el {
                Expr::If { test, then, els } => cur = (test, then, els),
                _ => break self.compile(el),
            }
        });
        let mut acc = Arc::clone(&rest);
        for ((_, body), test) in arms.iter().zip(tests).rev() {
            let then = Arc::clone(body);
            let tail = acc;
            let node: Exec = Box::new(move |ev, f| {
                if test(ev, f)? {
                    then(ev, f)
                } else {
                    tail(ev, f)
                }
            });
            acc = Arc::new(node);
        }
        Some(crate::vm_ops::cond_dispatch_code(
            site, local, arms, rest, acc,
        ))
    }

    /// A branch test: comparisons and predicates compute the truth
    /// value directly.
    fn compile_test(&mut self, expr: &Expr) -> Test {
        if let Some(test) = self.short_circuit_test(expr) {
            return test;
        }
        if let Expr::DirectNative(call) = expr {
            if let Some(test) = self.try_vector_nth_peek_gt_test(expr, call) {
                return test;
            }
            if let Some(test) = self.try_compare_nth_test(expr, call) {
                return test;
            }
            if let Some(ctor) = crate::vm_ops::test_ctor(call) {
                let ops = self.in_place_operands(call);
                return ctor.code(site_of(call), ops);
            }
        }
        let e = self.compile(expr);
        Box::new(move |ev, f| Ok(e(ev, f)?.is_truthy()))
    }

    /// Evaluate `>(nth vector (peek stack)) rhs` without boxing integer
    /// items. Persistent vectors and subvector windows share this path.
    fn try_vector_nth_peek_gt_test(&mut self, expr: &Expr, call: &DirectCall) -> Option<Test> {
        let (target, stack, rhs, sites) = self.vector_nth_peek_gt_operands(call)?;
        let site = next_site();
        let fallback = self.compile(expr);
        Some(Box::new(move |ev, frame| {
            if ev.group_valid(site, |ev| sites_ok(&sites, ev)) {
                if let Some(result) =
                    vector_nth_peek_gt_fast(target.get(frame), stack.get(frame), rhs.get(frame))
                {
                    return Ok(result);
                }
            }
            Ok(fallback(ev, frame)?.is_truthy())
        }))
    }

    fn vector_nth_peek_gt_operands(
        &mut self,
        call: &DirectCall,
    ) -> Option<(
        crate::vm_ops::InPlace,
        crate::vm_ops::InPlace,
        crate::vm_ops::InPlace,
        [crate::vm_ops::Site; 3],
    )> {
        if crate::vm_ops::core_name(call) != Some(">") {
            return None;
        }
        let [index_expr, rhs_expr] = call.args.as_slice() else {
            return None;
        };
        let nth = core_call(index_expr, "nth", 2)?;
        let [coll, peek_expr] = call_args::<2>(nth)?;
        let peek = core_call(peek_expr, "peek", 1)?;
        let [stack] = call_args::<1>(peek)?;
        Some((
            self.in_place(coll)?,
            self.in_place(stack)?,
            self.in_place(rhs_expr)?,
            [call, nth, peek].map(|call| crate::vm_ops::Site::new(site_of(call))),
        ))
    }

    /// Fuse `pos?(compare(...))` when a comparison operand is a vector
    /// `nth`. The comparison can inspect that item in place rather than
    /// cloning it into a temporary `Value`.
    fn try_compare_nth_test(&mut self, expr: &Expr, call: &DirectCall) -> Option<Test> {
        let compare = compare_pos_call(call)?;
        let [left, right] = call_args::<2>(compare)?;
        let (left, left_nth) = self.compare_read(left)?;
        let (right, right_nth) = self.compare_read(right)?;
        if left_nth.is_none() && right_nth.is_none() {
            return None;
        }
        let mut sites = vec![
            crate::vm_ops::Site::new(site_of(call)),
            crate::vm_ops::Site::new(site_of(compare)),
        ];
        sites.extend(left_nth);
        sites.extend(right_nth);
        let site = next_site();
        let span = compare.span;
        let fallback = self.compile(expr);
        Some(Box::new(move |ev, frame| {
            if !ev.group_valid(site, |ev| sites_ok(&sites, ev)) {
                return Ok(fallback(ev, frame)?.is_truthy());
            }
            let Some(ordering) = compare_reads(&left, &right, frame) else {
                return Ok(fallback(ev, frame)?.is_truthy());
            };
            let ordering = ordering.map_err(|err| ev.with_native_span(span, |ev| ev.throw(err)))?;
            Ok(ordering == std::cmp::Ordering::Greater)
        }))
    }

    /// A comparison operand available without evaluating an arbitrary
    /// expression: either a local/literal or `(nth vector index)`.
    fn compare_read(&mut self, expr: &Expr) -> Option<(CompareRead, Option<crate::vm_ops::Site>)> {
        if let Some(nth) = core_call(expr, "nth", 2) {
            let [coll, index] = call_args::<2>(nth)?;
            Some((
                CompareRead::Nth(self.in_place(coll)?, self.in_place(index)?),
                Some(crate::vm_ops::Site::new(site_of(nth))),
            ))
        } else {
            Some((CompareRead::Value(self.in_place(expr)?), None))
        }
    }

    /// An `and`/`or` step in test position (#226): `(let* [g a] (if
    /// g b g))` is `a`'s truth and then `b`'s, `(let* [g a] (if g g
    /// b))` `a`'s or else `b`'s — when `b` never reads `g`, `g`'s
    /// value is never needed, so neither step builds one.
    fn short_circuit_test(&mut self, expr: &Expr) -> Option<Test> {
        let g = self.visible();
        let (a, b, and) = and_or_shape(expr, g)?;
        let base = self.scopes.last().expect("a scope is always open").base;
        if crate::vm_live::may_read(b, base, g + 1, g) {
            return None;
        }
        let ta = self.compile_test(a);
        let mark = self.mark();
        // `g`'s lexical slot (its register is never written: no read).
        self.push_local();
        let tb = self.compile_test(b);
        self.reset(mark);
        Some(if and {
            Box::new(move |ev, f| Ok(ta(ev, f)? && tb(ev, f)?))
        } else {
            Box::new(move |ev, f| Ok(ta(ev, f)? || tb(ev, f)?))
        })
    }

    /// A specialized or intrinsic call's operands: locals read in
    /// place (never moved out).
    fn in_place_operands(&mut self, call: &DirectCall) -> Vec<Operand> {
        call.args.iter().map(|a| self.operand(a, false)).collect()
    }

    /// `let`: a symbol's init writes its register directly (no
    /// step closure); destructuring binds through its step.
    /// An inlined closure call: the args bind to fresh registers
    /// like the site's own `let`, then the shifted body runs there —
    /// while the var still holds the analyzed closure, else the
    /// ordinary `Invoke` road.
    fn compile_inline(&mut self, inlined: &InlineCall) -> Exec {
        // A param shares the caller's register when its arg is a
        // local the caller keeps (no copy in or drop out; the body
        // never moves it, see `moves`), and binds nothing when the
        // body never reads it and its arg has no effects. The rest
        // get registers reserved up front, below everything the args
        // compile: later args (loops resetting freed registers)
        // allocate strictly above, so binding each arg right after
        // evaluating it can never clobber an earlier one.
        let mark = self.mark();
        let n = inlined.args.len();
        let (last, read) =
            crate::vm_live::last_uses_and_reads(&inlined.body, inlined.base, inlined.base + n);
        let ways: Vec<Param> = (0..n)
            .map(|i| self.inline_param(&inlined.args, i, read[i]))
            .collect();
        let regs: Vec<usize> = (ways.iter())
            .map(|w| match w {
                Param::Share(r) => *r,
                Param::Bind | Param::Skip => self.alloc(),
            })
            .collect();
        let mut binds: Vec<(usize, Exec)> = Vec::new();
        for ((w, a), r) in ways.iter().zip(&inlined.args).zip(&regs) {
            if let Param::Bind = w {
                binds.push((*r, self.compile(a)));
            }
        }
        let (next, nregs) = {
            let s = self.scope();
            (s.next, s.nregs)
        };
        let mut shared = self.scope().shared.clone();
        shared.extend(ways.iter().filter_map(|w| match w {
            Param::Share(r) => Some(*r),
            _ => None,
        }));
        self.scopes.push(Scope {
            base: inlined.base,
            locals: regs,
            next,
            nregs,
            captures: Vec::new(),
            rec: Vec::new(),
            recur: Arc::from([]),
            last,
            shared,
        });
        let body = self.compile_body(&inlined.body);
        let site_scope = self.scopes.pop().expect("site scope");
        let s = self.scope();
        s.nregs = s.nregs.max(site_scope.nregs);
        self.reset(mark);
        let site = next_site();
        let var = inlined.var.clone();
        let expect = Arc::clone(&inlined.expect);
        let head = Expr::Global(inlined.var.clone());
        let fallback = self.compile_general_invoke(&head, &inlined.args, inlined.span);
        Box::new(move |ev, f| {
            if !ev.site_root_valid(site, &var, &expect) {
                return fallback(ev, f);
            }
            for (r, init) in &binds {
                let v = init(ev, f)?;
                set_reg(&mut f.regs[*r], v);
            }
            body(ev, f)
        })
    }

    /// How [`Self::compile_inline`] passes arg `i`, which the body
    /// reads when `read` (see there).
    fn inline_param(&mut self, args: &[Expr], i: usize, read: bool) -> Param {
        let arg = &args[i];
        let Expr::Local(j) = arg else {
            let pure = matches!(arg, Expr::Literal(_) | Expr::Quote(_));
            return if read || !pure {
                Param::Bind
            } else {
                Param::Skip
            };
        };
        if !read {
            return Param::Skip;
        }
        // A later arg's read may move the local out (its last use)
        // before the body runs.
        let visible = self.visible();
        let later = args[i + 1..].iter().any(|a| match a {
            Expr::Local(k) => k == j,
            Expr::Literal(_) | Expr::Quote(_) | Expr::Global(_) | Expr::VarRef(_) => false,
            other => crate::vm_live::may_read(other, 0, visible, *j),
        });
        match self.resolve(*j) {
            Loc::Reg(r) if !later && !self.is_last(arg) => Param::Share(r),
            _ => Param::Bind,
        }
    }

    fn compile_let(&mut self, bindings: &[(Pattern, Expr)], body: &[Expr]) -> Exec {
        if let Some(code) = self.try_table_probes(bindings, body) {
            return code;
        }
        self.compile_let_plain(bindings, body)
    }

    /// Fuse a let that builds a geometric-progression table only to
    /// probe it a bounded number of times (Pohlig-Hellman
    /// `subgroup-log`): instead of associating all `q` entries and
    /// looking each probe up, every probe scans the progression
    /// directly for the last matching index (a `q`-entry table for
    /// one lookup becomes one linear pass). The let's other
    /// inits, the digit test, the probe key, and the tail exprs
    /// run their ordinary compiled code in order, so effects and
    /// errors land exactly where the stepping program puts them;
    /// the unread table register stays nil. Anything else runs
    /// the ordinary let — directly when a core op is rebound,
    /// resumed past the evaluated inits when a guard value
    /// misses (a non-`Int` bound, a zero or negating modulus, a
    /// possibly overflowing product, or more than eight digits).
    /// A table-probe hoisted read: locals bound before the digit
    /// loop, never the table itself (its register stays empty).
    fn probe_hoist(
        &mut self,
        e: &Expr,
        table_idx: usize,
        d: usize,
    ) -> Option<crate::vm_ops::InPlace> {
        match e {
            Expr::Local(i) if *i == table_idx || *i >= d => None,
            _ => self.in_place(e),
        }
    }

    /// Table-probe hoisted reads: `[e, q, g, p, c0, j0, k0]`.
    fn probe_hoists(
        &mut self,
        shape: &ProbeTable,
        table_idx: usize,
        d: usize,
    ) -> Option<[crate::vm_ops::InPlace; 7]> {
        Some([
            self.probe_hoist(shape.e, table_idx, d)?,
            self.probe_hoist(shape.q, table_idx, d)?,
            self.probe_hoist(shape.g, table_idx, d)?,
            self.probe_hoist(shape.p, table_idx, d)?,
            self.probe_hoist(shape.c0, table_idx, d)?,
            self.probe_hoist(shape.j0, table_idx, d)?,
            self.probe_hoist(shape.k0, table_idx, d)?,
        ])
    }

    /// Compile table-probe loop inits: registers plus the present
    /// ones' execs.
    fn probe_linits(&mut self, linits: &[Option<&Expr>]) -> (Vec<usize>, Vec<(usize, Exec)>) {
        let mut lregs: Vec<usize> = Vec::with_capacity(linits.len());
        let mut lexecs: Vec<(usize, Exec)> = Vec::with_capacity(linits.len());
        for (li, init) in linits.iter().enumerate() {
            match init {
                None => {
                    lregs.push(self.push_local());
                }
                Some(e) => {
                    lexecs.push((li, self.compile(e)));
                    lregs.push(self.push_local());
                }
            }
        }
        (lregs, lexecs)
    }

    fn try_table_probes(&mut self, bindings: &[(Pattern, Expr)], body: &[Expr]) -> Option<Exec> {
        kernels_on().then_some(())?;
        let base = self.visible();
        let shape = probe_table_shape(bindings, body, base)?;
        let table_idx = base + shape.table_pos;
        let d = base + bindings.len();
        let mark = self.mark();
        let full = self.compile_let_plain(bindings, body);
        let mut regs: Vec<usize> = Vec::with_capacity(bindings.len());
        let mut inits: Vec<Exec> = Vec::with_capacity(bindings.len());
        for (_, init) in bindings.iter() {
            inits.push(self.compile(init));
            regs.push(self.push_local());
        }
        let [e_ip, q_ip, g_ip, p_ip, c0_ip, j0_ip, k0_ip] =
            self.probe_hoists(&shape, table_idx, d)?;
        let digit = self.compile(shape.digit);
        let mut dregs: Vec<usize> = Vec::with_capacity(4);
        let mut dxinits: Vec<Exec> = Vec::with_capacity(3);
        // Digit inits after the counter's (its pure read skips
        // evaluation); the counter register takes the value.
        dregs.push(self.push_local());
        for dinit in shape.dxinits {
            dxinits.push(self.compile(dinit));
            dregs.push(self.push_local());
        }
        let saved = std::mem::replace(&mut self.scope().recur, dregs.clone().into());
        let test = self.compile(shape.digit_test);
        let key = self.compile(shape.key);
        let (lregs, lexecs) = self.probe_linits(&shape.linits);
        let dk_reg = lregs[shape.dk_pos];
        let mut steps: Vec<Exec> = Vec::with_capacity(4);
        for s in &shape.steps {
            steps.push(self.compile(s));
        }
        self.scope().recur = saved;
        let sites = shape_sites_ref(&shape.sites);
        let ops = TableProbeOps {
            full,
            inits,
            regs,
            table_pos: shape.table_pos,
            e_ip,
            q_ip,
            g_ip,
            p_ip,
            c0_ip,
            j0_ip,
            k0_ip,
            digit,
            dregs,
            dxinits,
            test,
            key,
            dk_reg,
            lexecs,
            lregs,
            steps,
            digit_twt: shape.digit_twt,
        };
        self.reset(mark);
        #[cfg(test)]
        TABLE_PROBES_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| table_probe_run(&ops, &sites, ev, f)))
    }

    /// A `let`'s ordinary code (split from [`compile_let`](Self::compile_let)
    /// so [`try_table_probes`](Self::try_table_probes) reuses it as its
    /// fallback).
    fn compile_let_plain(&mut self, bindings: &[(Pattern, Expr)], body: &[Expr]) -> Exec {
        let mark = self.mark();
        let mut steps: Vec<LetStep> = Vec::with_capacity(bindings.len());
        for (pat, init) in bindings {
            let init = self.compile(init);
            steps.push(if matches!(pat, Pattern::Symbol(_)) {
                LetStep::Name(self.push_local(), init)
            } else {
                LetStep::Unpack(self.bind_step(pat, init))
            });
        }
        let body = self.compile_body(body);
        self.reset(mark);
        Box::new(move |ev, f| {
            for step in &steps {
                match step {
                    LetStep::Name(r, init) => {
                        let v = init(ev, f)?;
                        set_reg(&mut f.regs[*r], v);
                    }
                    LetStep::Unpack(step) => {
                        step(ev, f)?;
                    }
                }
            }
            body(ev, f)
        })
    }

    /// Bind one evaluated init to a destructuring pattern's registers
    /// (allocated in [`crate::expr::pattern_names`] order, like the
    /// analyzer's locals).
    fn bind_step(&mut self, pat: &Pattern, init: Exec) -> Exec {
        let raw = self.alloc();
        let step = self.destructure_step(pat, raw);
        Box::new(move |ev, f| {
            let v = init(ev, f)?;
            f.regs[raw] = v;
            step(ev, f)
        })
    }

    /// Destructure the value in register `raw` into the pattern's
    /// names (registers allocated here, in [`crate::expr::pattern_names`] order).
    /// `:or` defaults evaluate on the tree evaluator against the
    /// frame visible before the names, like `bind_pattern`.
    fn destructure_step(&mut self, pat: &Pattern, raw: usize) -> Exec {
        let env_locs = crate::vm_live::has_defaults(pat).then(|| self.visible_locs());
        let regs: Vec<usize> = (0..pattern_count(pat)).map(|_| self.push_local()).collect();
        let inline = inline_unpack(pat);
        let pat = pat.clone();
        Box::new(move |ev, f| {
            // A destructured parameter has no lexical name for its raw slot.
            // Keeping it alive here shares every nested accumulator with the
            // body and forces persistent updates to copy their storage.
            let v = std::mem::replace(&mut f.regs[raw], Value::Nil);
            if inline
                .as_ref()
                .is_some_and(|u| unpack_inline(u, &v, &regs, f))
            {
                return Ok(Value::Nil);
            }
            let env = env_locs
                .as_ref()
                .map_or_else(Env::new, |locs| frame_env(f, locs));
            let mut out = Vec::with_capacity(regs.len());
            ev.destructure_in(&pat, &v, &env, &mut out)?;
            for (r, v) in regs.iter().zip(out) {
                f.regs[*r] = v;
            }
            Ok(Value::Nil)
        })
    }

    /// `loop`: each binding's raw value takes a register (a symbol's
    /// is its own); destructured bindings unpack after every write,
    /// initial and `recur`, in order.
    fn compile_loop(&mut self, bindings: &[(Pattern, Expr)], body: &Arc<[Expr]>) -> Exec {
        if let Some(code) = self.try_argmin_loop(bindings, body) {
            return code;
        }
        if let Some(code) = self.try_bfs_loop(bindings, body) {
            return code;
        }
        if let Some(code) = self.try_ts_level(bindings, body) {
            return code;
        }
        if let Some(code) = self.try_matrix_row(bindings, body) {
            return code;
        }
        let code = self.compile_loop_code(bindings, body);
        Box::new(move |ev, f| run_loop(ev, f, &code))
    }

    /// A best-index loop (see [`argmin_shape`]): the counter scans
    /// for the smallest key without stepping, allocating keys, or
    /// calling `compare`. All reads are pure, so any guard miss —
    /// rebound core ops, a non-`Int` bound, or a row the kernel
    /// declines — runs the ordinary loop.
    fn try_argmin_loop(
        &mut self,
        bindings: &[(Pattern, Expr)],
        body: &Arc<[Expr]>,
    ) -> Option<Exec> {
        kernels_on().then_some(())?;
        let shape = argmin_shape(bindings, body, self.visible())?;
        let mark = self.mark();
        let fallback = self.compile_loop_code(bindings, body);
        let m_op = self.operand(shape.m, true);
        let done = self.in_place(shape.done)?;
        let arrs = self.in_place(shape.arrs)?;
        let now = self.in_place(shape.now)?;
        let mut vecs = Vec::with_capacity(2 + shape.elem_vecs.len());
        vecs.push(done);
        vecs.push(arrs);
        for e in &shape.elem_vecs {
            vecs.push(self.in_place(e)?);
        }
        let sites = shape_sites(&shape.sites);
        let group = next_site();
        let (i0, b0, k, b_elems) = (shape.i0, shape.b0, shape.k, shape.b_elems);
        self.reset(mark);
        Some(Box::new(move |ev, f| {
            if !ev.group_valid(group, |ev| sites_ok(&sites, ev)) {
                return run_loop(ev, f, &fallback);
            }
            let Value::Int(m) = m_op.eval(ev, f)? else {
                return run_loop(ev, f, &fallback);
            };
            let row: Vec<Value> = vecs.iter().map(|ip| ip.get(f).clone()).collect();
            match crate::vm_ops::argmin_select(&row, now.get(f), m, i0 as usize, b0, &k, &b_elems) {
                Some(best) => Ok(Value::Int(best)),
                None => run_loop(ev, f, &fallback),
            }
        }))
    }

    /// A BFS loop (see [`bfs_shape`]): distances over flat buffers
    /// instead of stepping queue/dist reduces. The inits evaluate
    /// once, as the loop's own would; any guard miss runs the
    /// ordinary loop with both already in their registers.
    fn try_bfs_loop(&mut self, bindings: &[(Pattern, Expr)], body: &Arc<[Expr]>) -> Option<Exec> {
        kernels_on().then_some(())?;
        let shape = bfs_shape(bindings, body, self.visible())?;
        let mark = self.mark();
        let fallback = self.compile_loop_code(bindings, body);
        let q_op = self.operand(shape.q_init, true);
        let d_op = self.operand(shape.d_init, true);
        let adj = self.in_place(shape.adj)?;
        let sites = shape_sites(&shape.sites);
        let group = next_site();
        self.reset(mark);
        #[cfg(test)]
        BFS_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !ev.group_valid(group, |ev| sites_ok(&sites, ev)) {
                return run_loop(ev, f, &fallback);
            }
            let q0 = q_op.eval(ev, f)?;
            let d0 = d_op.eval(ev, f)?;
            match crate::vm_ops::bfs_distances(&q0, &d0, adj.get(f)) {
                Some(v) => Ok(v),
                None => run_loop_seeded2(ev, f, &fallback, q0, d0),
            }
        }))
    }

    /// A level-order queue loop (see [`ts_shape`]): a FIFO of
    /// nils and `[v left right]` int-nodes drains natively into
    /// the accumulator; anything else seeds the ordinary loop.
    /// The inits evaluate once, in order, as the loop's own
    /// would.
    fn try_ts_level(&mut self, bindings: &[(Pattern, Expr)], body: &Arc<[Expr]>) -> Option<Exec> {
        kernels_on().then_some(())?;
        let shape = ts_shape(bindings, body, self.visible())?;
        let mark = self.mark();
        let fallback = self.compile_loop_code(bindings, body);
        let q_op = self.operand(shape.q_init, true);
        let acc_op = self.operand(shape.acc_init, true);
        let sites = shape_sites(&shape.sites);
        let tomb = shape.tomb.clone();
        let group = next_site();
        self.reset(mark);
        #[cfg(test)]
        TSLEVEL_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !ev.group_valid(group, |ev| sites_ok(&sites, ev)) {
                return run_loop(ev, f, &fallback);
            }
            let q0 = q_op.eval(ev, f)?;
            let acc0 = acc_op.eval(ev, f)?;
            ts_walk(ev, f, q0, acc0, &fallback, &tomb)
        }))
    }

    /// A matrix-row loop (see [`mat_row_shape`]): one row
    /// recomputed over flat `Double` buffers instead of stepping
    /// `assoc-in` cells. The inits evaluate once, as the loop's own
    /// would; any guard miss runs the ordinary loop with both
    /// already in their registers.
    fn try_matrix_row(&mut self, bindings: &[(Pattern, Expr)], body: &Arc<[Expr]>) -> Option<Exec> {
        kernels_on().then_some(())?;
        let shape = mat_row_shape(bindings, body, self.visible())?;
        let r = self.visible() + 1;
        let mark = self.mark();
        let fallback = self.compile_loop_code(bindings, body);
        let ops = MatRowOps {
            j0: self.operand(shape.j_init, true),
            seed: self.operand(shape.seed, true),
            m: self.operand(shape.m, true),
            i: self.operand(shape.i, false),
            k: self.operand(shape.k, false),
            f: self.operand(shape.f, false),
            r1: (fill_local(shape.r1) != Some(r)).then(|| self.operand(shape.r1, false)),
            r2: (fill_local(shape.r2) != Some(r)).then(|| self.operand(shape.r2, false)),
        };
        let sites = shape_sites(&shape.sites);
        let group = next_site();
        let (op, op2, a_first, f_first) = (shape.op, shape.op2, shape.a_first, shape.f_first);
        self.reset(mark);
        #[cfg(test)]
        MAT_ROW_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !ev.group_valid(group, |ev| sites_ok(&sites, ev)) {
                return run_loop(ev, f, &fallback);
            }
            mat_row_run(&ops, op, op2, a_first, f_first, ev, f, &fallback)
        }))
    }

    /// A loop's runnable code: binding steps plus the fused, flat,
    /// or plain body (split from [`compile_loop`](Self::compile_loop)
    /// so the loop kernels reuse it as their fallback).
    fn compile_loop_code(&mut self, bindings: &[(Pattern, Expr)], body: &Arc<[Expr]>) -> LoopCode {
        let mark = self.mark();
        let mut steps: Vec<LoopStep> = Vec::with_capacity(bindings.len());
        for (pat, init) in bindings {
            let init = self.compile(init);
            steps.push(if matches!(pat, Pattern::Symbol(_)) {
                (self.push_local(), init, None)
            } else {
                let raw = self.alloc();
                (raw, init, Some(self.destructure_step(pat, raw)))
            });
        }
        let targets: Arc<[usize]> = steps.iter().map(|(r, ..)| *r).collect();
        let unpacks = steps.iter().any(|(_, _, u)| u.is_some());
        let saved = std::mem::replace(&mut self.scope().recur, Arc::clone(&targets));
        let fused = self.try_fused_loop(body, &targets, unpacks);
        let flat = if fused.is_none() && !unpacks {
            Some(self.compile_flat_loop(body, targets.len()))
        } else {
            None
        };
        let int_fused = fused.as_ref().is_some_and(|f| f.int.is_some());
        let code = if fused.is_some() || flat.is_some() {
            konst(Value::Nil)
        } else {
            self.compile_body(body)
        };
        let scalar = (!unpacks && !int_fused).then(|| self.lazy_scalar(body));
        self.scope().recur = saved;
        self.reset(mark);
        LoopCode {
            steps,
            targets,
            body: code,
            unpacks,
            fused,
            flat,
            scalar,
        }
    }

    /// What a loop's scalar program compiles from once the loop runs
    /// hot (see [`LazyScalar`]): the body compiled already, so every
    /// outer local it reads has its place in the scope.
    fn lazy_scalar(&self, body: &Arc<[Expr]>) -> LazyScalar {
        let s = self.scopes.last().expect("a scope is always open");
        LazyScalar {
            body: Arc::clone(body),
            scope_base: s.base,
            regs: s.locals.as_slice().into(),
            rec: s.rec.as_slice().into(),
            captures: s.captures.iter().map(|(i, _)| *i).collect(),
            entries: AtomicU32::new(0),
            heat: AtomicU32::new(0),
            prog: OnceLock::new(),
        }
    }

    /// Detect the fused loop shape: a single-form body that is an
    /// `if` with a bare terminal `recur` in exactly one branch.
    /// Parts compile in `compile_if` order (test, then, els) so
    /// register allocation and last-use moves match the generic
    /// path exactly.
    fn try_fused_loop(
        &mut self,
        body: &[Expr],
        targets: &[usize],
        unpacks: bool,
    ) -> Option<FusedLoop> {
        let arity = targets.len();
        let [Expr::If { test, then, els }] = body else {
            return None;
        };
        let (recur_args, recur_when_true) =
            match (terminal_recur(then, arity), terminal_recur(els, arity)) {
                (Some(args), None) => (args, true),
                (None, Some(args)) => (args, false),
                _ => return None,
            };
        let test_code = self.compile_test(test);
        // Compile in source order: then-branch before els-branch.
        let (then_ops, exit) = if recur_when_true {
            let ops: Vec<Operand> = recur_args.iter().map(|a| self.operand(a, true)).collect();
            (ops, self.compile(els))
        } else {
            let exit = self.compile(then);
            let ops: Vec<Operand> = recur_args.iter().map(|a| self.operand(a, true)).collect();
            (ops, exit)
        };
        // Classified last (pure inspection over the same AST;
        // `resolve` is idempotent once the parts compiled).
        let int = if unpacks {
            None
        } else {
            self.try_int_fused(test, recur_args, targets, &then_ops)
        };
        Some(FusedLoop {
            test: test_code,
            exit,
            ops: then_ops,
            recur_when_true,
            int,
        })
    }

    /// An unboxed source for `e`: an `Int` literal, or a local
    /// (loop variables by state position; other registers are
    /// loop-invariant, captures immutable).
    fn int_src(&mut self, e: &Expr, targets: &[usize]) -> Option<IntSrc> {
        match e {
            Expr::Literal(Value::Int(n)) => Some(IntSrc::Kst(*n)),
            Expr::Local(idx) => match self.resolve(*idx) {
                Loc::Reg(r) => Some(match targets.iter().position(|t| *t == r) {
                    Some(p) => IntSrc::State(p),
                    None => IntSrc::Reg(r),
                }),
                Loc::Up(u) => Some(IntSrc::Up(u)),
                Loc::Rec(_) => None,
            },
            _ => None,
        }
    }

    /// An unboxed operand for a `recur` argument (its site is
    /// recorded only when the whole call classifies).
    fn int_operand(
        &mut self,
        e: &Expr,
        targets: &[usize],
        sites: &mut Vec<crate::vm_ops::Site>,
    ) -> Option<IntOperand> {
        if let Expr::DirectNative(call) = e {
            if let Some(ctor) = crate::vm_ops::int_value_op(call) {
                let op = match ctor {
                    crate::vm_ops::IntCtor::One(op) => {
                        IntOperand::One(op, self.int_src(&call.args[0], targets)?)
                    }
                    crate::vm_ops::IntCtor::Two(op) => IntOperand::Two(
                        op,
                        self.int_src(&call.args[0], targets)?,
                        self.int_src(&call.args[1], targets)?,
                    ),
                };
                sites.push(crate::vm_ops::Site::new(site_of(call)));
                return Some(op);
            }
        }
        self.int_src(e, targets).map(IntOperand::Src)
    }

    /// An unboxed test for the loop's branch (see
    /// [`int_operand`](Self::int_operand)).
    fn int_test(
        &mut self,
        e: &Expr,
        targets: &[usize],
        sites: &mut Vec<crate::vm_ops::Site>,
    ) -> Option<IntTest> {
        let Expr::DirectNative(call) = e else {
            return None;
        };
        let test = match crate::vm_ops::int_test_op(call)? {
            crate::vm_ops::IntTestCtor::One(op) => {
                IntTest::One(op, self.int_src(&call.args[0], targets)?)
            }
            crate::vm_ops::IntTestCtor::Two(op) => IntTest::Two(
                op,
                self.int_src(&call.args[0], targets)?,
                self.int_src(&call.args[1], targets)?,
            ),
        };
        sites.push(crate::vm_ops::Site::new(site_of(call)));
        Some(test)
    }

    /// The unboxed program for a fused loop, when the test and
    /// every `recur` operand mirror on `i64` and no compiled
    /// operand moves a non-target register out (a last-use take
    /// the unboxed stretch would not perform).
    fn try_int_fused(
        &mut self,
        test: &Expr,
        recur_args: &[Expr],
        targets: &[usize],
        ops: &[Operand],
    ) -> Option<IntFused> {
        // Defensive: liveness never marks a loop-carried read as
        // last-use (the boxed road would break too), but a
        // non-target take must not slip past the stretch.
        let clear = !ops.iter().any(|op| match op {
            Operand::Loc(Loc::Reg(r), true) => !targets.contains(r),
            _ => false,
        });
        clear
            .then(|| self.build_int_fused(test, recur_args, targets))
            .flatten()
    }

    fn build_int_fused(
        &mut self,
        test: &Expr,
        recur_args: &[Expr],
        targets: &[usize],
    ) -> Option<IntFused> {
        let mut sites = Vec::new();
        let test = self.int_test(test, targets, &mut sites)?;
        let mut int_ops = Vec::with_capacity(recur_args.len());
        for a in recur_args {
            int_ops.push(self.int_operand(a, targets, &mut sites)?);
        }
        Some(IntFused {
            test,
            ops: int_ops.into_boxed_slice(),
            sites: sites.into_boxed_slice(),
        })
    }

    /// Compile a loop body to flat steps (see [`FlatLoop`]).
    /// Leaf forms compile through the ordinary paths, in exactly
    /// the order `compile_body`/`compile_let`/`compile_if` compile
    /// them, so register allocation and last-use moves match the
    /// generic loop exactly.
    fn compile_flat_loop(&mut self, body: &[Expr], arity: usize) -> FlatLoop {
        let mut steps = Vec::new();
        self.flat_body_tail(&mut steps, body, arity);
        FlatLoop {
            steps: steps.into_boxed_slice(),
        }
    }

    /// A body in tail position: statements, then the tail form.
    fn flat_body_tail(&mut self, steps: &mut Vec<Step>, body: &[Expr], arity: usize) {
        match body.split_last() {
            None => steps.push(Step::Exit(konst(Value::Nil))),
            Some((last, rest)) => {
                for e in rest {
                    self.flat_stmt(steps, e, arity);
                }
                self.flat_tail(steps, last, arity);
            }
        }
    }

    /// One form in tail position: every path ends in `Recur` or
    /// `Exit`, so an `if` needs no joining jump.
    fn flat_tail(&mut self, steps: &mut Vec<Step>, e: &Expr, arity: usize) {
        match e {
            Expr::Recur(args) if args.len() == arity => {
                let ops: Vec<Operand> = args.iter().map(|a| self.operand(a, true)).collect();
                steps.push(Step::Recur(ops.into_boxed_slice()));
            }
            Expr::If { test, then, els } => {
                let test = self.compile_test(test);
                let jump = steps.len();
                steps.push(Step::JumpUnless(test, usize::MAX));
                self.flat_tail(steps, then, arity);
                patch_jump(steps, jump);
                self.flat_tail(steps, els, arity);
            }
            Expr::Let { bindings, body } => self.flat_let(steps, bindings, body, arity, true),
            Expr::Do(body) => self.flat_body_tail(steps, body, arity),
            _ => steps.push(Step::Exit(self.compile(e))),
        }
    }

    /// One form in statement position (its value is discarded).
    fn flat_stmt(&mut self, steps: &mut Vec<Step>, e: &Expr, arity: usize) {
        match e {
            Expr::If { test, then, els } => self.flat_if_stmt(steps, test, then, els, arity),
            Expr::Let { bindings, body } => self.flat_let(steps, bindings, body, arity, false),
            Expr::Do(body) => {
                for e in body {
                    self.flat_stmt(steps, e, arity);
                }
            }
            _ => steps.push(Step::Eval(self.compile_effect(e))),
        }
    }

    /// A statement `if`: a literal-nil branch needs no step (the
    /// `when`/`when-not` shapes), anything else joins after.
    /// Branches compile in source order, like `compile_if`.
    fn flat_if_stmt(
        &mut self,
        steps: &mut Vec<Step>,
        test: &Expr,
        then: &Expr,
        els: &Expr,
        arity: usize,
    ) {
        let test = self.compile_test(test);
        let jump = steps.len();
        steps.push(Step::JumpUnless(test, usize::MAX));
        if is_nil_literal(then) {
            let end = steps.len();
            steps.push(Step::Jump(usize::MAX));
            patch_jump(steps, jump);
            self.flat_stmt(steps, els, arity);
            patch_jump(steps, end);
            return;
        }
        self.flat_stmt(steps, then, arity);
        if is_nil_literal(els) {
            patch_jump(steps, jump);
            return;
        }
        let end = steps.len();
        steps.push(Step::Jump(usize::MAX));
        patch_jump(steps, jump);
        self.flat_stmt(steps, els, arity);
        patch_jump(steps, end);
    }

    /// A `let` as flat steps: bindings in order (each init
    /// compiles before its register is pushed, like
    /// `compile_let`), then the body in tail or statement flow.
    fn flat_let(
        &mut self,
        steps: &mut Vec<Step>,
        bindings: &[(Pattern, Expr)],
        body: &[Expr],
        arity: usize,
        tail: bool,
    ) {
        let mark = self.mark();
        for (pat, init) in bindings {
            let init = self.compile(init);
            steps.push(if matches!(pat, Pattern::Symbol(_)) {
                Step::Set(self.push_local(), init)
            } else {
                Step::Unpack(self.bind_step(pat, init))
            });
        }
        if tail {
            self.flat_body_tail(steps, body, arity);
        } else {
            for e in body {
                self.flat_stmt(steps, e, arity);
            }
        }
        self.reset(mark);
    }

    /// `recur`: every arg evaluates (in order), then the target
    /// registers take them; the empty signal says they are written.
    fn compile_recur(&mut self, args: &[Expr]) -> Exec {
        let targets = Arc::clone(&self.scope().recur);
        let ops: Vec<Operand> = args.iter().map(|a| self.operand(a, true)).collect();
        match (&targets[..], ops.len()) {
            (&[r], 1) => recur1(r, ops),
            (&[r0, r1], 2) => recur2([r0, r1], ops),
            (&[r0, r1, r2], 3) => recur3([r0, r1, r2], ops),
            (&[r0, r1, r2, r3], 4) => recur4([r0, r1, r2, r3], ops),
            _ => recur_n(targets, ops),
        }
    }

    /// Compile a fn's arities in a fresh scope whose params start at
    /// lexical index `base`; the result's capture list reads the
    /// enclosing scope.
    fn compile_fun(
        &mut self,
        fun: &FunExpr,
        base: usize,
        rec: Vec<usize>,
    ) -> (Arc<CompiledFun>, Vec<(usize, Loc)>) {
        self.scopes.push(Scope::new(base, rec));
        let arities: Box<[_]> = fun
            .arities
            .iter()
            .enumerate()
            .map(|(i, a)| self.compile_arity(i, a, &fun.arities))
            .collect();
        let scope = self.scopes.pop().expect("the fn scope");
        let scalar_scope = arities.iter().any(|a| a.scalar.is_some()).then(|| {
            Box::new(ScalarScope {
                rec: scope.rec.into(),
                captures: scope.captures.iter().map(|(index, _)| *index).collect(),
            })
        });
        let compiled = CompiledFun {
            display: Arc::from(fun.display.as_str()),
            source: Arc::clone(&fun.arities),
            base,
            arities,
            scalar_scope,
        };
        (Arc::new(compiled), scope.captures)
    }

    /// Memoize a pure branching recursion (see [`memo_rec_shape`]):
    /// results key by params while the self var holds this code and
    /// every core op stays put, like `clojure.core/memoize`
    /// (effects, if any escape the allowlist's reasoning, run once
    /// per distinct args). Anything else runs the ordinary body —
    /// directly past capacity, and without storing on a site miss,
    /// a transient param, or an error.
    /// Fuse a preorder tree build (see [`ts_build_shape`]): the
    /// self and static globals resolve per call, so redefs stay
    /// ordinary; token vectors with integer positions build
    /// natively, and anything else runs the ordinary body over
    /// the same args.
    fn try_ts_build_exec(shape: TsBuild, source: &Arc<[Arity]>, body: Exec) -> Exec {
        let sites = shape_sites(&shape.sites);
        let self_var = shape.self_var;
        let static_var = shape.static_var;
        let null_tok = shape.null_tok;
        let source = Arc::clone(source);
        let body = Arc::new(body);
        #[cfg(test)]
        TSBUILD_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(move |ev, f| {
            let ordinary = |ev: &mut Evaluator, f: &mut Frame| (*body)(ev, f);
            if !sites_ok(&sites, ev) {
                return ordinary(ev, f);
            }
            if !is_native_static(ev, &static_var) {
                return ordinary(ev, f);
            }
            let root = ev.deref_var_cached(self_var.id, &self_var.sym);
            let same = crate::ext::as_closure(&root)
                .map(|c| Arc::ptr_eq(&c.arities, &source))
                .unwrap_or(false);
            if !same {
                return ordinary(ev, f);
            }
            let Value::Vector(toks) = &f.regs[0] else {
                return ordinary(ev, f);
            };
            let Value::Int(pos) = &f.regs[1] else {
                return ordinary(ev, f);
            };
            let Ok(idx) = usize::try_from(*pos) else {
                return ordinary(ev, f);
            };
            match ts_build_run(toks, idx, &null_tok) {
                Some(v) => Ok(v),
                None => ordinary(ev, f),
            }
        })
    }

    fn try_memo_rec(
        shape: MemoRec,
        nargs: usize,
        bind: Option<Exec>,
        body: Exec,
        source: &Arc<[Arity]>,
    ) -> Exec {
        let sites: Vec<crate::vm_ops::Site> = shape
            .sites
            .iter()
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
        let var = shape.self_var;
        let source = Arc::clone(source);
        let memo = Mutex::new(MemoRecTable::new());
        let depth = AtomicU64::new(0);
        let disabled = AtomicBool::new(false);
        #[cfg(test)]
        MEMO_REC_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(move |ev, f| {
            match memo_rec_probe(ev, f, &sites, &var, &source, &memo, &disabled, nargs) {
                MemoProbe::Hit(v) => Ok(v),
                MemoProbe::Ordinary => memo_ordinary(ev, f, &bind, &body),
                MemoProbe::Miss(key) => {
                    memo_rec_miss(ev, f, &memo, &depth, &disabled, &bind, &body, *key)
                }
            }
        })
    }

    /// Fuse a backtracking search (see [`nq_backtrack_shape`]):
    /// while the self var holds this code and every core op stays
    /// put, int seeds run the native DFS (guards check membership
    /// counts, solutions run the compiled base); anything else —
    /// a site miss, a redefined var, a non-int row, a non-vector
    /// board, a non-set guard, or a row past `n` — runs ordinary.
    /// Compile an n-queens base under the fn's own scope (its
    /// reads see the params, like the body's); only `cur` is live
    /// in the synthesized frame, which is all the base may read.
    fn nq_base_exec(&mut self, base_expr: &Expr, base: usize) -> Arc<NqBase> {
        let saved = std::mem::take(&mut self.scope().last);
        self.scope().last =
            crate::vm_live::last_uses(std::slice::from_ref(base_expr), base, base + 6);
        let base_exec = self.compile(base_expr);
        self.scope().last = saved;
        // `cur` is the fn's own third param: a register.
        let s = self.scope();
        let cur = s.locals[base + 2 - s.base];
        Arc::new(NqBase::Exec {
            exec: base_exec,
            nregs: self.scope().nregs,
            cur,
        })
    }

    fn try_nq_exec(
        &mut self,
        shape: NqShape,
        base: usize,
        source: &Arc<[Arity]>,
        body: Exec,
    ) -> Exec {
        let sites: Vec<crate::vm_ops::Site> = shape
            .sites
            .iter()
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
        let var = shape.self_var;
        let source = Arc::clone(source);
        let nq_base = self.nq_base_exec(shape.base, base);
        let guards: SmallVec<[(usize, QueenKey); 4]> = shape.guards.into_iter().collect();
        let conj = shape.conj;
        let hit_prunes = shape.hit_prunes;
        #[cfg(test)]
        NQ_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(move |ev, f| {
            let ordinary = |ev: &mut Evaluator, f: &mut Frame| body(ev, f);
            if !sites_ok(&sites, ev) {
                return ordinary(ev, f);
            }
            let root = ev.deref_var_cached(var.id, &var.sym);
            let same = crate::ext::as_closure(&root)
                .map(|c| Arc::ptr_eq(&c.arities, &source))
                .unwrap_or(false);
            if !same {
                return ordinary(ev, f);
            }
            match nq_start(ev, f.regs, &guards, &conj, hit_prunes, &nq_base) {
                Some(out) => out,
                None => ordinary(ev, f),
            }
        })
    }

    /// Fuse a kd-visit range search (see [`kd_visit_shape`]):
    /// while the self var holds this code, the helpers match, and
    /// every bypassed op stays put, int query bounds run the
    /// native traversal (predicates inline, points buffer
    /// directly); anything else runs the ordinary body, as does
    /// each exotic node within a fused run.
    fn try_kd_exec(&mut self, shape: KdVisit, source: &Arc<[Arity]>, body: Exec) -> Exec {
        let sites: Vec<crate::vm_ops::Site> = shape
            .sites
            .iter()
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
        let var = shape.self_var;
        let source = Arc::clone(source);
        let disj_var = shape.disj_var;
        let ins_var = shape.ins_var;
        let rep_var = shape.rep_var;
        let leaf = Value::Keyword(shape.leaf_kw);
        let pt = Value::Keyword(shape.pt_kw);
        let split = Value::Keyword(shape.split_kw);
        let axis = Value::Keyword(shape.axis_kw);
        let arms = shape.arms.map(|pair| {
            pair.map(|arm| KdArmRt {
                kid: Value::Keyword(arm.kid_kw),
                updates: KdUpdates::from_vec(arm.updates),
            })
        });
        let helpers = Mutex::new(KdHelpers {
            disj: None,
            ins: None,
            rep: None,
            rep_kws: None,
            sites: Vec::new(),
        });
        let body = Arc::new(body);
        let nregs = self.scope().nregs;
        #[cfg(test)]
        KD_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(move |ev, f| {
            let ordinary = |ev: &mut Evaluator, f: &mut Frame| (*body)(ev, f);
            if !sites_ok(&sites, ev) {
                return ordinary(ev, f);
            }
            let root = ev.deref_var_cached(var.id, &var.sym);
            let same = crate::ext::as_closure(&root)
                .map(|c| Arc::ptr_eq(&c.arities, &source))
                .unwrap_or(false);
            if !same {
                return ordinary(ev, f);
            }
            let Some((rep_root, rep_kws)) = kd_helpers(ev, &helpers, &disj_var, &ins_var, &rep_var)
            else {
                return ordinary(ev, f);
            };
            let Some((node, q, b)) = kd_exec_regs(f.regs) else {
                return ordinary(ev, f);
            };
            let ctx = KdCtx {
                q,
                leaf: leaf.clone(),
                pt: pt.clone(),
                split: split.clone(),
                axis: axis.clone(),
                arms: arms.clone(),
                rep: KdRepRt {
                    leaf: Value::Keyword(rep_kws.leaf),
                    pt: Value::Keyword(rep_kws.pt),
                    left: Value::Keyword(rep_kws.left),
                    right: Value::Keyword(rep_kws.right),
                    root: rep_root,
                },
                body: KernBody::Exec {
                    body: Arc::clone(&body),
                    nregs,
                },
            };
            let mut out: Vec<Value> = Vec::new();
            kd_visit(ev, &ctx, &node, b, &mut out)?;
            Ok(Value::Vector(Vector::from_vec(out)))
        })
    }

    /// Fuse a partition build (see [`pt_build_shape`]): while
    /// the self var holds this code, the helpers match, and every
    /// bypassed op stays put, the native build bisects, bounds,
    /// and maps directly; anything else runs the ordinary body,
    /// as does each exotic node within a fused run.
    fn try_pt_exec(&mut self, shape: PtBuild, source: &Arc<[Arity]>, body: Exec) -> Exec {
        let sites: Vec<crate::vm_ops::Site> = shape
            .sites
            .iter()
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
        let var = shape.self_var;
        let source = Arc::clone(source);
        let bisect_var = shape.bisect_var;
        let tri_var = shape.tri_var;
        let leaf_keys = shape.leaf_keys;
        let leaf_flag = shape.leaf_flag;
        let leaf_count = shape.leaf_count;
        let node_keys = shape.node_keys;
        let node_flag = shape.node_flag;
        let wleaf = shape.wleaf_kw;
        let helpers = Mutex::new(PtHelpers {
            bisect: None,
            tri: None,
            minmax: None,
            sites: Vec::new(),
        });
        let body = Arc::new(body);
        let nregs = self.scope().nregs;
        #[cfg(test)]
        PT_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(move |ev, f| {
            let ordinary = |ev: &mut Evaluator, f: &mut Frame| (*body)(ev, f);
            if !sites_ok(&sites, ev) {
                return ordinary(ev, f);
            }
            let root = ev.deref_var_cached(var.id, &var.sym);
            let same = crate::ext::as_closure(&root)
                .map(|c| Arc::ptr_eq(&c.arities, &source))
                .unwrap_or(false);
            if !same {
                return ordinary(ev, f);
            }
            if pt_helpers(ev, &helpers, &bisect_var, &tri_var).is_none() {
                return ordinary(ev, f);
            }
            let ctx = PtCtx {
                pts: f.regs[0].clone(),
                leaf_keys: leaf_keys.clone(),
                leaf_flag: leaf_flag.clone(),
                leaf_count: leaf_count.clone(),
                node_keys: node_keys.clone(),
                node_flag: node_flag.clone(),
                wleaf: wleaf.clone(),
                body: KernBody::Exec {
                    body: Arc::clone(&body),
                    nregs,
                },
            };
            let idx = f.regs[1].clone();
            pt_build(ev, &ctx, &idx)
        })
    }

    /// Fuse an accumulate loop (see [`bw_accumulate_shape`]):
    /// while every bypassed op stays put and the `+` vars hold
    /// core addition, validated doubles run the native triple
    /// loop; anything else runs the ordinary body.
    fn try_bw_acc_exec(&mut self, shape: BwAccumulate, body: Exec) -> Exec {
        let sites: Vec<crate::vm_ops::Site> = shape
            .sites
            .iter()
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
        let keys = shape.keys;
        let plus_vars = shape.plus_vars;
        let body = Arc::new(body);
        let nregs = self.scope().nregs;
        #[cfg(test)]
        BWACC_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(move |ev, f| {
            let ordinary = |ev: &mut Evaluator, f: &mut Frame| (*body)(ev, f);
            if !sites_ok(&sites, ev) {
                return ordinary(ev, f);
            }
            for v in &plus_vars {
                let root = ev.deref_var_cached(v.id, &v.sym);
                if !pt_is_core(&root, "clojure.core/+") {
                    return ordinary(ev, f);
                }
            }
            let ctx = BwAccCtx {
                keys: keys.clone(),
                body: KernBody::Exec {
                    body: Arc::clone(&body),
                    nregs,
                },
            };
            let ac = f.regs[0].clone();
            let s = f.regs[1].clone();
            let obs = f.regs[2].clone();
            let gam = f.regs[3].clone();
            let xi = f.regs[4].clone();
            bw_accumulate_run(ev, &ctx, &ac, &s, &obs, &gam, &xi)
        })
    }

    /// Fuse an xis loop (see [`bw_xis_shape`]): while the
    /// xi-prod helper matches and every bypassed op stays put,
    /// validated doubles run the native double loops; anything
    /// else runs the ordinary body.
    fn try_bw_xis_exec(&mut self, shape: BwXis, body: Exec) -> Exec {
        let sites: Vec<crate::vm_ops::Site> = shape
            .sites
            .iter()
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .collect();
        let xiprod_var = shape.xiprod_var;
        let plus_var = shape.plus_var;
        let helpers = Mutex::new(BwXisHelpers {
            code: None,
            sites: Vec::new(),
        });
        let body = Arc::new(body);
        let nregs = self.scope().nregs;
        #[cfg(test)]
        BWXIS_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(move |ev, f| {
            let ordinary = |ev: &mut Evaluator, f: &mut Frame| (*body)(ev, f);
            if !sites_ok(&sites, ev) {
                return ordinary(ev, f);
            }
            if bw_xis_helper(ev, &helpers, &xiprod_var).is_none() {
                return ordinary(ev, f);
            }
            let root = ev.deref_var_cached(plus_var.id, &plus_var.sym);
            if !pt_is_core(&root, "clojure.core/+") {
                return ordinary(ev, f);
            }
            let ctx = BwXisCtx {
                body: KernBody::Exec {
                    body: Arc::clone(&body),
                    nregs,
                },
            };
            let al = f.regs[0].clone();
            let be = f.regs[1].clone();
            let a = f.regs[2].clone();
            let b = f.regs[3].clone();
            let obs = f.regs[4].clone();
            bw_xis_run(ev, &ctx, &al, &be, &a, &b, &obs)
        })
    }

    /// An arity matching a program-specific kernel's shape runs
    /// that kernel (the binding and body ride along as its
    /// fallback); anything else hands them back.
    #[allow(clippy::type_complexity)]
    fn kernel_arity(
        &mut self,
        arity: &Arity,
        base: usize,
        source: &Arc<[Arity]>,
        npats: usize,
        bind: Option<Exec>,
        body: Exec,
    ) -> Result<Exec, (Option<Exec>, Exec)> {
        if !kernels_on() {
            return Err((bind, body));
        }
        let Some(bind) = bind else {
            return self.kernel_symbol_arity(arity, base, source, npats, body);
        };
        // Destructured params: only the memo (it absorbs binding).
        match memo_rec_match(arity, base) {
            Some(shape) => Ok(Self::try_memo_rec(shape, npats, Some(bind), body, source)),
            None => Err((Some(bind), body)),
        }
    }

    /// [`Self::kernel_arity`] over plain symbol params (no binding
    /// step).
    #[allow(clippy::type_complexity)]
    fn kernel_symbol_arity(
        &mut self,
        arity: &Arity,
        base: usize,
        source: &Arc<[Arity]>,
        npats: usize,
        body: Exec,
    ) -> Result<Exec, (Option<Exec>, Exec)> {
        // The backtracker is more specific than the memo (which
        // would only memoize the ordinary search), and the other
        // kernels beat memoization too (it would still run the
        // ordinary search or loops first), so the memo goes last.
        if let Some(shape) = nq_backtrack_shape(arity, base).filter(|s| s.guards.len() <= 4) {
            return Ok(self.try_nq_exec(shape, base, source, body));
        }
        if let Some(shape) = kd_visit_shape(arity, base) {
            return Ok(self.try_kd_exec(shape, source, body));
        }
        if let Some(shape) = pt_build_shape(arity, base) {
            return Ok(self.try_pt_exec(shape, source, body));
        }
        if let Some(shape) = bw_xis_shape(arity, base) {
            return Ok(self.try_bw_xis_exec(shape, body));
        }
        if let Some(shape) = bw_accumulate_shape(arity, base) {
            return Ok(self.try_bw_acc_exec(shape, body));
        }
        if let Some(shape) = ts_build_shape(arity, base) {
            return Ok(Self::try_ts_build_exec(shape, source, body));
        }
        if let Some(shape) = memo_rec_match(arity, base) {
            // The memo absorbs binding (keys read raw args first);
            // tier-up would bypass it, so it stays off.
            return Ok(Self::try_memo_rec(shape, npats, None, body, source));
        }
        Err((None, body))
    }

    fn compile_arity(
        &mut self,
        index: usize,
        arity: &Arity,
        source: &Arc<[Arity]>,
    ) -> CompiledArity {
        let pats: Vec<&Pattern> = arity.fixed.iter().chain(arity.rest.iter()).collect();
        let s = self.scope();
        s.locals.clear();
        s.next = pats.len();
        s.nregs = pats.len();
        s.recur = (0..pats.len()).collect();
        let mut binds: Vec<Exec> = Vec::new();
        for (raw, pat) in pats.iter().enumerate() {
            if matches!(pat, Pattern::Symbol(_)) {
                self.scope().locals.push(raw);
            } else {
                binds.push(self.destructure_step(pat, raw));
            }
        }
        let (base, visible) = {
            let s = self.scopes.last().expect("the fn scope");
            (s.base, s.base + s.locals.len())
        };
        self.scope().last = crate::vm_live::last_uses(&arity.body, base, visible);
        let body = self.compile_body(&arity.body);
        let bind = arity_bind(binds);
        let (bind, body) = match self.kernel_arity(arity, base, source, pats.len(), bind, body) {
            Ok(wrapped) => {
                return CompiledArity {
                    fixed: arity.fixed.len(),
                    variadic: arity.rest.is_some(),
                    nregs: self.scope().nregs,
                    bind: None,
                    body: wrapped,
                    scalar: None,
                };
            }
            Err(plain) => plain,
        };
        let scalar = (bind.is_none() && arity.rest.is_none() && (1..=8).contains(&pats.len()))
            .then(|| {
                Box::new(ScalarArity {
                    arity: index,
                    calls: AtomicU32::new(0),
                    program: OnceLock::new(),
                })
            });
        CompiledArity {
            fixed: arity.fixed.len(),
            variadic: arity.rest.is_some(),
            nregs: self.scope().nregs,
            bind,
            body,
            scalar,
        }
    }

    fn compile_fn(&mut self, expr: &Expr, fun: &FunExpr) -> Exec {
        self.compile_closure(expr, fun).0
    }

    /// A closure value plus its compiled fn (the scalar tier-up
    /// primes the fn's program; see [`Self::try_mapv_inline`]).
    fn compile_closure(&mut self, expr: &Expr, fun: &FunExpr) -> (Exec, Arc<CompiledFun>) {
        let base = self.visible();
        let (compiled, captures) = self.compile_fun(fun, base, Vec::new());
        let inline_body = self.in_inline_body;
        let scope = self.scope();
        let captures: Vec<_> = captures
            .into_iter()
            .map(|(lexical, loc)| {
                let moved = matches!(loc, Loc::Reg(r) if !scope.shared.contains(&r))
                    && !inline_body
                    && scope.last.can_move_capture(expr, lexical - scope.base);
                (loc, moved)
            })
            .collect();
        let fun = Arc::clone(&compiled);
        let exec: Exec = Box::new(move |ev, f| {
            let captured = captures
                .iter()
                .map(|(loc, moved)| match loc {
                    Loc::Reg(reg) if *moved => std::mem::replace(&mut f.regs[*reg], Value::Nil),
                    _ => f.get(*loc).clone(),
                })
                .collect();
            Ok(make_closure(ev, &compiled, captured, None))
        });
        (exec, fun)
    }

    /// `letfn` (and named `fn`s, the analyzer's one-fn `letfn`): the
    /// names take registers here; inside the fns they are the group
    /// slots, filled once every sibling exists.
    fn compile_letfn(&mut self, fns: &[(String, FunExpr)], body: &[Expr]) -> Exec {
        let mark = self.mark();
        let visible = self.visible();
        let names: Vec<usize> = fns.iter().map(|_| self.push_local()).collect();
        let rec: Vec<usize> = (visible..visible + fns.len()).collect();
        let funs: Vec<_> = fns
            .iter()
            .map(|(_, fun)| self.compile_fun(fun, visible + fns.len(), rec.clone()))
            .collect();
        let body = self.compile_body(body);
        self.reset(mark);
        Box::new(move |ev, f| {
            let group = Arc::new(OnceLock::new());
            let mut made: Vec<Value> = Vec::with_capacity(funs.len());
            for (fun, captures) in &funs {
                let captured = capture(f, captures);
                made.push(make_closure(ev, fun, captured, Some(Arc::clone(&group))));
            }
            for (r, v) in names.iter().zip(&made) {
                f.regs[*r] = v.clone();
            }
            let _ = group.set(made.into_boxed_slice());
            body(ev, f)
        })
    }

    /// `lazy-seq*`: the body as a zero-arity closure (the JVM's
    /// `(fn* [] body)`, a `recur` target), forced by the seq.
    fn compile_lazy_seq(&mut self, body: &[Expr]) -> Exec {
        let (compiled, captures) = self.compile_thunk("lazy-seq", body);
        Box::new(move |_, f| {
            let captured = capture(f, &captures);
            let thunk = closure_value(0, &compiled, captured, None);
            Ok(crate::lazy::call0_value(thunk))
        })
    }

    /// `delay*`: a zero-arity closure (named like the tree
    /// evaluator's) trapped in an unrealized delay.
    fn compile_delay(&mut self, display: &str, body: &[Expr]) -> Exec {
        let (compiled, captures) = self.compile_thunk(display, body);
        Box::new(move |ev, f| {
            let captured = capture(f, &captures);
            let thunk = make_closure(ev, &compiled, captured, None);
            Ok(Value::Delay(clj_value::Delay::new(thunk)))
        })
    }

    fn compile_thunk(
        &mut self,
        display: &str,
        body: &[Expr],
    ) -> (Arc<CompiledFun>, Vec<(usize, Loc)>) {
        let fun = FunExpr {
            display: display.to_owned(),
            arities: Arc::from([Arity {
                fixed: Vec::new(),
                rest: None,
                body: body.to_vec(),
            }]),
        };
        let base = self.visible();
        self.compile_fun(&fun, base, Vec::new())
    }

    /// `try`: like the tree evaluator's — a panic unwinding through
    /// the body still runs `finally`; the first matching `catch`
    /// (by class hierarchy) binds the throwable in its register.
    fn compile_try(&mut self, body: &[Expr], catches: &[Catch], finally_body: &[Expr]) -> Exec {
        let body = self.compile_body(body);
        let handlers: Vec<(String, usize, Exec)> = catches
            .iter()
            .map(|c| {
                let mark = self.mark();
                let r = self.push_local();
                let handler = self.compile_body(&c.body);
                self.reset(mark);
                (c.class.clone(), r, handler)
            })
            .collect();
        let fin = self.compile_body(finally_body);
        let code = TryCode {
            body,
            handlers,
            fin,
        };
        Box::new(move |ev, f| run_try(ev, f, &code))
    }

    fn compile_case(
        &mut self,
        expr: &Expr,
        default: &Expr,
        cases: &[(i32, Expr, Expr)],
        shape: CaseShape,
    ) -> Exec {
        let target = self.compile(expr);
        let default = self.compile(default);
        let cases: Vec<(i32, Exec, Exec)> = cases
            .iter()
            .map(|(k, t, then)| (*k, self.compile(t), self.compile(then)))
            .collect();
        Box::new(move |ev, f| {
            let v = target(ev, f)?;
            let Some((probe, key)) = ev.case_probe(v, shape.shift, shape.mask, shape.test)? else {
                return default(ev, f);
            };
            match cases.iter().find(|(k, ..)| *k == key) {
                None => default(ev, f),
                Some((k, _, then)) if shape.test != CaseTest::Int && shape.skip.contains(k) => {
                    then(ev, f)
                }
                Some((_, t, then)) => {
                    let tv = t(ev, f)?;
                    if crate::lazy::equiv_vals(ev, &probe, &tv)? {
                        then(ev, f)
                    } else {
                        default(ev, f)
                    }
                }
            }
        })
    }

    fn compile_assert(&mut self, test: &Expr, message: Option<&Expr>, form: &str) -> Exec {
        let test = self.compile(test);
        let message = message.map(|m| self.compile(m));
        let form = form.to_owned();
        Box::new(move |ev, f| {
            if test(ev, f)?.is_truthy() {
                return Ok(Value::Nil);
            }
            let message = match &message {
                Some(m) => Some(m(ev, f)?),
                None => None,
            };
            Err(ev.assert_failed(message, &form))
        })
    }

    /// An invocation: the head, then the args in order. A VM closure
    /// with a fixed arity for the arg count takes them straight into
    /// its registers.
    fn compile_invoke(&mut self, head: &Expr, args: &[Expr], span: Span) -> Exec {
        if let Expr::Literal(Value::Keyword(kw)) = head {
            if let Some(exec) = self.compile_literal_keyword_invoke(kw, args, span) {
                return exec;
            }
        }
        if let Some(exec) = self.try_deque_member(head, args, span) {
            return exec;
        }
        if let Some(exec) = self.try_static_pow(head, args, span) {
            return exec;
        }
        if let Some(exec) = self.try_static_abs(head, args, span) {
            return exec;
        }
        self.compile_general_invoke(head, args, span)
    }

    fn compile_general_invoke(&mut self, head: &Expr, args: &[Expr], span: Span) -> Exec {
        let head = self.compile(head);
        let args: Vec<Operand> = args.iter().map(|a| self.operand(a, true)).collect();
        Box::new(move |ev, f| {
            let callee = head(ev, f)?;
            if let Some((code, arity)) = fixed_target(&callee, args.len()) {
                return call_fixed(ev, f, code, arity, &args);
            }
            let mut values: SmallVec<[Value; 4]> = SmallVec::new();
            eval_operands(ev, f, &args, &mut values)?;
            call_value(ev, &callee, &mut values, span)
        })
    }

    fn try_deque_member(&mut self, head: &Expr, args: &[Expr], span: Span) -> Option<Exec> {
        let (var, member, receiver, arg) = deque_method_shape(head, args)?;
        let receiver = self.in_place(receiver)?;
        let arg = match arg {
            None => None,
            Some(arg) => Some(self.in_place(arg)?),
        };
        let site = next_site();
        let var = var.clone();
        let fallback = self.compile_general_invoke(head, args, span);
        Some(Box::new(move |ev, frame| {
            let Some(deque) = crate::emucoll::as_deque(receiver.get(frame)) else {
                return fallback(ev, frame);
            };
            if !ev.group_valid(site, |ev| is_method_dispatch(ev, &var)) {
                return fallback(ev, frame);
            }
            let operands = arg
                .as_ref()
                .map_or(&[][..], |a| std::slice::from_ref(a.get(frame)));
            member
                .call(deque, operands)
                .map_err(|err| ev.with_native_span(span, |ev| ev.throw(err)))
        }))
    }

    /// Fast-path literal keyword invocations (`(:kw target)` or `(:kw target fallback)`).
    fn compile_literal_keyword_invoke(
        &mut self,
        kw: &clj_value::Keyword,
        args: &[Expr],
        span: Span,
    ) -> Option<Exec> {
        if args.len() == 1 {
            let target = self.operand(&args[0], false);
            let kw_val = Value::Keyword(kw.clone());
            Some(Box::new(move |ev, f| {
                let comp = target.computed(ev, f)?;
                let m = target.read(f, comp.as_ref());
                if let Some(v) = crate::vm_intrinsics::get_of(m, &kw_val, None) {
                    return Ok(v);
                }
                let mut values: SmallVec<[Value; 4]> = SmallVec::new();
                values.push(m.clone());
                call_value(ev, &kw_val, &mut values, span)
            }))
        } else if args.len() == 2 {
            let target = self.operand(&args[0], false);
            let fallback = self.operand(&args[1], false);
            let kw_val = Value::Keyword(kw.clone());
            Some(Box::new(move |ev, f| {
                let comp_target = target.computed(ev, f)?;
                let comp_fb = fallback.computed(ev, f)?;
                let m = target.read(f, comp_target.as_ref());
                let fb = fallback.read(f, comp_fb.as_ref());
                if let Some(v) = crate::vm_intrinsics::get_of(m, &kw_val, Some(fb)) {
                    return Ok(v);
                }
                let mut values: SmallVec<[Value; 4]> = SmallVec::new();
                values.push(m.clone());
                values.push(fb.clone());
                call_value(ev, &kw_val, &mut values, span)
            }))
        } else {
            None
        }
    }

    /// A direct-call operand; `may_move` lets a last-use local move
    /// out (not for intrinsics, which read locals in place).
    fn operand(&mut self, expr: &Expr, may_move: bool) -> Operand {
        match expr {
            Expr::Literal(v) => Operand::Const(v.clone()),
            Expr::MapLit(pairs, meta) if pairs.is_empty() => {
                Operand::Const(Value::Map(clj_value::new_map().with_meta(meta.clone())))
            }
            Expr::VecLit(elems, meta) if elems.is_empty() => {
                Operand::Const(Value::Vector(Vector::new_sync().with_meta(meta.clone())))
            }
            Expr::SetLit(elems, meta) if elems.is_empty() => {
                Operand::Const(Value::Set(clj_value::new_set().with_meta(meta.clone())))
            }
            Expr::Local(idx) => {
                let loc = self.resolve(*idx);
                Operand::Loc(loc, may_move && self.moves(expr, loc))
            }
            other => Operand::Exec(self.compile(other)),
        }
    }

    /// `compile_direct` fusions, first half (in priority order;
    /// see each `try_*`).
    fn compile_direct_fused_a(&mut self, call: &DirectCall) -> Option<Exec> {
        if let Some(code) = self.try_assoc_conj(call, false) {
            return Some(code);
        }
        if let Some(code) = self.try_trim_vector_tail(call) {
            return Some(code);
        }
        if let Some(code) = self.try_reduce_reversed(call) {
            return Some(code);
        }
        if let Some(code) = self.try_nth_peek(call) {
            return Some(code);
        }
        if let Some(code) = self.try_conj_disj(call) {
            return Some(code);
        }
        if let Some(code) = self.try_vec_concat(call) {
            return Some(code);
        }
        if let Some(code) = self.try_vec_sort_by(call) {
            return Some(code);
        }
        if let Some(code) = self.try_for_count(call) {
            return Some(code);
        }
        if let Some(code) = self.try_for_reduce(call) {
            return Some(code);
        }
        if let Some(code) = self.try_doseq_print(call) {
            return Some(code);
        }
        if let Some(code) = self.try_mapv_map_str(call) {
            return Some(code);
        }
        if let Some(code) = self.try_mapv_inline(call) {
            return Some(code);
        }
        None
    }

    /// `compile_direct` fusions, second half (in priority order;
    /// see each `try_*`).
    fn compile_direct_fused_b(&mut self, call: &DirectCall) -> Option<Exec> {
        if let Some(code) = self.try_mapv_multi(call) {
            return Some(code);
        }
        if let Some(code) = self.try_redgw_reduce(call) {
            return Some(code);
        }
        if let Some(code) = self.try_reduce_inline(call) {
            return Some(code);
        }
        if let Some(code) = self.try_reduce_fold_map(call) {
            return Some(code);
        }
        if let Some(code) = self.try_some_prefix(call) {
            return Some(code);
        }
        if let Some(code) = self.try_some_compare(call) {
            return Some(code);
        }
        if let Some(code) = self.try_some_map_kv(call) {
            return Some(code);
        }
        if let Some(code) = self.try_some_inline(call) {
            return Some(code);
        }
        if let Some(code) = self.try_every_inline(call) {
            return Some(code);
        }
        if let Some(code) = self.try_count_eq(call) {
            return Some(code);
        }
        if let Some(code) = self.try_count_filter(call) {
            return Some(code);
        }
        if let Some(code) = self.try_update_arith(call) {
            return Some(code);
        }
        if let Some(code) = self.try_update_in_arith(call) {
            return Some(code);
        }
        None
    }

    /// A direct-threaded native call: validated like the tree
    /// evaluator's `DirectNative`; the hot core ops compile per
    /// operand shape ([`crate::vm_ops`]), the other intrinsics read
    /// registers and literals in place.
    fn compile_direct(&mut self, call: &DirectCall) -> Exec {
        if let Some(code) = self.compile_direct_fused_a(call) {
            return code;
        }
        if let Some(code) = self.compile_direct_fused_b(call) {
            return code;
        }
        self.compile_direct_plain(call)
    }

    /// Fuse `(vec (concat ...))` over all-vector parts into one
    /// parts-appending pass (see [`crate::coll::vec_concat_owned`]):
    /// no lazy seq between the concat and its realization. Mixed
    /// parts run the ordinary call (the lazy collector packs
    /// ranges and windows faster than item-by-item splicing), as
    /// does anything else (a rebound `vec`/`concat`).
    fn try_vec_concat(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([arg], Some("vec")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
            return None;
        };
        let Expr::DirectNative(inner) = arg else {
            return None;
        };
        if crate::vm_ops::core_name(inner) != Some("concat") {
            return None;
        }
        let sites = [call, inner].map(|c| crate::vm_ops::Site::new(site_of(c)));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let parts: Vec<Operand> = inner.args.iter().map(|a| self.operand(a, true)).collect();
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            let mut values: SmallVec<[Value; 4]> = SmallVec::new();
            eval_operands(ev, f, &parts, &mut values)?;
            // Every part shape walks through the same collector
            // `vec` uses (see `vec_concat_owned`): vectors splice
            // by move, nils vanish, and seqs (lazy `for` results,
            // `rest` tails, ranges) step directly with no
            // intermediate concat thunk per call.
            ev.with_native_span(span, |ev| {
                crate::coll::vec_concat_owned(ev, values).map_err(|e| ev.throw(e))
            })
        }))
    }

    /// `(vec (sort-by ...))` sorts straight into a vector: no lazy
    /// seq between the sort and its realization. Anything else (a
    /// rebound `vec`/`sort-by`) runs the ordinary call.
    fn try_vec_sort_by(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([arg], Some("vec")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
            return None;
        };
        let Expr::DirectNative(inner) = arg else {
            return None;
        };
        if crate::vm_ops::core_name(inner) != Some("sort-by") {
            return None;
        }
        let sites = [call, inner].map(|c| crate::vm_ops::Site::new(site_of(c)));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let parts: Vec<Operand> = inner.args.iter().map(|a| self.operand(a, true)).collect();
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            let mut values: SmallVec<[Value; 4]> = SmallVec::new();
            eval_operands(ev, f, &parts, &mut values)?;
            ev.with_native_span(span, |ev| {
                crate::seqs::sort_by_vector(ev, values).map_err(|e| ev.throw(e))
            })
        }))
    }

    /// Freeze-plan for inlined params: enclosing reads of `body`
    /// outside `pats`, as `(lexical, live, frozen)` triples (see
    /// [`Self::try_mapv_inline`]).
    fn frozen_enclosing(
        &mut self,
        body: &[Expr],
        pats: &[&Pattern],
        total: usize,
        base: usize,
    ) -> Vec<(usize, usize, usize)> {
        let (sbase, regs) = {
            let scope = self.scope();
            (scope.base, scope.locals.clone())
        };
        crate::vm_live::free_enclosing(body, pats, total, base)
            .into_iter()
            .filter(|lex| *lex >= sbase)
            .map(|lex| (lex, regs[lex - sbase], self.alloc()))
            .collect()
    }

    /// Point the body's enclosing reads at their frozen clones
    /// (see [`Self::try_mapv_inline`]), and back after the body.
    /// Entries are `(lexical, live, frozen)`; params bound since
    /// stay.
    fn freeze_enclosing(&mut self, frozen: &[(usize, usize, usize)]) {
        let scope = self.scope();
        let base = scope.base;
        for (lex, _, dst) in frozen {
            scope.locals[lex - base] = *dst;
        }
    }

    /// Restore the enclosing reads after [`Self::freeze_enclosing`].
    fn unfreeze_enclosing(&mut self, frozen: &[(usize, usize, usize)]) {
        let scope = self.scope();
        let base = scope.base;
        for (lex, src, _) in frozen {
            scope.locals[lex - base] = *src;
        }
    }

    /// Bind one inlined HOF parameter in the caller's frame: a
    /// plain symbol takes its register directly (like
    /// [`Self::compile_arity`]'s raw slot); a destructured
    /// pattern takes a raw register plus the unpacking step.
    /// Params bind in order, so body locals number like the
    /// fn's own (see [`crate::expr::pattern_names`]).
    fn bind_inline_param(&mut self, pat: &Pattern) -> InlineParam {
        match pat {
            Pattern::Symbol(_) => InlineParam {
                raw: self.push_local(),
                bind: None,
            },
            _ => {
                let raw = self.alloc();
                let bind = self.destructure_step(pat, raw);
                InlineParam {
                    raw,
                    bind: Some(bind),
                }
            }
        }
    }

    /// Inline `(mapv fn coll)` over a one-arg anonymous fn literal:
    /// the body runs in the caller's frame per item (no call per
    /// element), collecting into a transient. Captures freeze up
    /// front (native closure semantics); destructured params
    /// unpack per item; past the hot threshold a primed scalar
    /// program takes over through the native. Anything else
    /// (multi-arity or named fns, bodies with their own loops,
    /// fns, recur or try, a rebound `mapv`) runs the ordinary
    /// direct call.
    fn try_mapv_inline(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([f, coll], Some("mapv")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
        else {
            return None;
        };
        let Expr::Fn(fun) = f else {
            return None;
        };
        // Anonymous only: named fns analyze to `LetFn`, so the display
        // arm never fires alone — it rides the rest check's line.
        let anon = fun.display.contains("/fn--");
        let [arity] = &fun.arities[..] else {
            return None;
        };
        if !anon || arity.rest.is_some() {
            return None;
        }
        let [elem_pat] = arity.fixed.as_slice() else {
            return None;
        };
        let (inlineable, has_call) = mapv_inlineable_nested(&arity.body);
        if !inlineable {
            return None;
        }
        // Tiering exists for bodies whose general calls the scalar
        // tier may fuse and unbox; anything else walks inline at
        // zero marginal cost (the tier needs symbol params, like
        // the scalar arity itself).
        let tiered = has_call && matches!(elem_pat, Pattern::Symbol(_));
        if mapv_static_parse_shape(arity) {
            // The native answers static numeric parses in one Rust
            // loop (see `try_mapv_static_parse`): per-item inlined
            // calls would only bypass it.
            return None;
        }
        let site = crate::vm_ops::Site::new(site_of(call));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        // Capture regs first (below the operands' temps, so the
        // operands never clobber them): one per enclosing local
        // the body may read. The body reads these frozen clones,
        // never the live registers the operands may move out of
        // (native closure semantics: captures freeze at creation,
        // before the operands evaluate). Locals the body never
        // reads stay unfrozen, so operands can still move them
        // (freezing everything would pin accumulators shared and
        // force per-step path copies); locals below the scope's
        // base are captures, which never move.
        let (fbase, ftotal) = {
            let scope = self.scope();
            (scope.base + scope.locals.len(), pattern_count(elem_pat))
        };
        let frozen = self.frozen_enclosing(&arity.body, &[elem_pat], ftotal, fbase);
        // Operands compile under the enclosing liveness (moves on,
        // exactly like the native call's): the init may move an
        // accumulator out of its register, so later steps update it
        // in place instead of path-copying per item. Temps freed
        // before params bind, so nested fns inside operands keep
        // their own bases.
        let om = self.mark();
        let input = self.operand(coll, true);
        self.reset(om);
        let base = self.visible();
        // Params bind at the fn's base and the body gets its own
        // last-uses (params and below stay put, temps move). The
        // enclosing locals swap to their frozen clones before the
        // params bind, so `:or` defaults (which read the visible
        // frame) see frozen values too.
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        // The tier-up kit (fn value plus tier state), compiled
        // under the freeze and before the params bind when the body
        // may tier (see try_reduce_inline).
        let tier_kit: Option<(Operand, Arc<CompiledFun>, Arc<InlineTier>)> = tiered.then(|| {
            let (fun_exec, fun) = self.compile_closure(f, fun);
            (
                Operand::Exec(fun_exec),
                fun,
                Arc::new(InlineTier::default()),
            )
        });
        let elem = self.bind_inline_param(elem_pat);
        let nlocals = self.visible() - base;
        self.scope().last = crate::vm_live::last_uses(&arity.body, base, base + nlocals);
        let was_inline_body = std::mem::replace(&mut self.in_inline_body, true);
        let body = self.compile_all(&arity.body);
        self.in_inline_body = was_inline_body;
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        let bind = elem.bind;
        let raw = elem.raw;
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let cur = input.eval(ev, f)?;
            if let Some(out) =
                inline_tier_up(ev, f, span, &tier_kit, &cur, crate::seqs::native_mapv_owned)
            {
                return out;
            }
            mapv_walk(ev, f, span, cur, raw, &bind, &body)
        }))
    }

    /// Inline `(mapv f c1 c2 ...)` over a multi-arg anonymous fn
    /// literal when every coll is a vector or a counted long
    /// range: the walk indexes them in lockstep to the shortest
    /// (no lazy map cell between the call and its realization),
    /// the body runs in the caller's frame per item. Anything
    /// else runs the ordinary call.
    fn try_mapv_multi(&mut self, call: &DirectCall) -> Option<Exec> {
        let (fun, colls, arity) = mapv_multi_shape(call)?;
        let site = crate::vm_ops::Site::new(site_of(call));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let pats: Vec<&Pattern> = arity.fixed.iter().collect();
        let total: usize = pats.iter().map(|p| pattern_count(p)).sum();
        let fbase = {
            let scope = self.scope();
            scope.base + scope.locals.len()
        };
        let frozen = self.frozen_enclosing(&arity.body, &pats, total, fbase);
        let mut ops = Vec::with_capacity(colls.len());
        for coll in colls {
            let om = self.mark();
            ops.push(self.operand(coll, true));
            self.reset(om);
        }
        let base = self.visible();
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let (fun_exec, _) = self.compile_closure(&call.args[0], fun);
        let fun_op = Operand::Exec(fun_exec);
        let mut params = Vec::with_capacity(arity.fixed.len());
        for pat in &arity.fixed {
            params.push(self.bind_inline_param(pat));
        }
        let nlocals = self.visible() - base;
        self.scope().last = crate::vm_live::last_uses(&arity.body, base, base + nlocals);
        let was_inline_body = std::mem::replace(&mut self.in_inline_body, true);
        let body = self.compile_all(&arity.body);
        self.in_inline_body = was_inline_body;
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let mut colls: SmallVec<[Value; 4]> = SmallVec::new();
            for op in &ops {
                colls.push(op.eval(ev, f)?);
            }
            if let Some(out) = mapv_multi_native(ev, f, span, &fun_op, &colls)? {
                return Ok(out);
            }
            mapv_multi_walk(ev, f, span, &colls, &params, &body)
        }))
    }

    /// Inline `(reduce fn init coll)` over a two-arg anonymous fn
    /// literal: the body runs in the caller's frame per item with
    /// the accumulator threaded through registers (no call per
    /// element). Destructured params unpack per item, like the
    /// fn's own binds. Eductions run the native (completing),
    /// and long ranges try the scalar tier first. Same shape
    /// rules as [`Self::try_mapv_inline`].
    fn try_reduce_inline(&mut self, call: &DirectCall) -> Option<Exec> {
        let ReduceInline {
            f,
            fun,
            init,
            coll,
            body: arity_body,
            acc_pat,
            elem_pat,
            tiered,
        } = reduce_inline_shape(call)?;
        let site = crate::vm_ops::Site::new(site_of(call));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        // Capture regs first, operands under the enclosing
        // liveness (moves on), params at the fn's base, body
        // over the frozen clones (see try_mapv_inline).
        let total = pattern_count(acc_pat) + pattern_count(elem_pat);
        let fbase = {
            let scope = self.scope();
            scope.base + scope.locals.len()
        };
        let frozen = self.frozen_enclosing(arity_body, &[acc_pat, elem_pat], total, fbase);
        // A `[s1 .. sn]` accumulator whose tails build the next tuple
        // keeps it in the pattern's registers (see `tuple_tails`); an
        // `n`-item literal init writes its items there too.
        let tuple = tuple_tails(acc_pat, arity_body);
        let om = self.mark();
        let acc_op = self.operand(init, true);
        self.reset(om);
        let items = self.tuple_init_items(tuple.as_ref().map(|(n, _)| *n), init);
        let om = self.mark();
        let coll_op = self.operand(coll, true);
        self.reset(om);
        let base = self.visible();
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        // The fn value for the guard paths below, compiled under
        // the freeze (its captures read the frozen regs, so it may
        // evaluate after the operands moved) and before the params
        // bind (its scope base is the enclosing count, like any
        // nested fn's). The tier state joins it only when the body
        // may tier (see try_mapv_inline).
        let (fun_exec, fun) = self.compile_closure(f, fun);
        let fun_op = Operand::Exec(fun_exec);
        let tier_kit: Option<(Arc<CompiledFun>, Arc<InlineTier>)> =
            tiered.then(|| (fun, Arc::new(InlineTier::default())));
        let acc = self.bind_inline_param(acc_pat);
        // A `[s1 .. sn]` accumulator whose tails build the next tuple
        // keeps it in the pattern's registers (see `tuple_tails`).
        let regs = tuple.as_ref().map(|(n, _)| self.last_locals(*n));
        let elem = self.bind_inline_param(elem_pat);
        let nlocals = self.visible() - base;
        let src: &[Expr] = tuple.as_ref().map_or(arity_body, |(_, b)| b);
        self.scope().last = crate::vm_live::last_uses(src, base, base + nlocals);
        let body = self.compile_recurring_to(src, regs.as_ref());
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        let acc_raw = acc.raw;
        let acc_bind = acc.bind;
        let elem_raw = elem.raw;
        let elem_bind = elem.bind;
        if let Some(regs) = regs {
            let run = TupleReduce {
                site,
                fallback,
                frozen,
                init: acc_op,
                items,
                coll: coll_op,
                fun: fun_op,
                span,
                acc: (acc_raw, acc_bind, regs),
                elem: (elem_raw, elem_bind),
                body,
            };
            return Some(Box::new(move |ev, f| run.run(ev, f)));
        }
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let acc_val = acc_op.eval(ev, f)?;
            let cur = coll_op.eval(ev, f)?;
            if let Some(out) = reduce_eduction(ev, f, span, &fun_op, &acc_val, &cur) {
                return out;
            }
            let (ranged, out) = reduce_ranged(ev, f, &fun_op, &acc_val, &cur);
            if let Some(out) = out {
                return out;
            }
            if let Some(out) =
                reduce_tier_up(ev, f, span, &tier_kit, &fun_op, &acc_val, &cur, ranged)
            {
                return out;
            }
            reduce_walk(
                ev, f, span, acc_val, cur, acc_raw, &acc_bind, elem_raw, &elem_bind, &body,
            )
        }))
    }

    /// A tuple reduce's literal init items (see [`tuple_tails`]): the
    /// operands of an `n`-item vector literal init, for the pattern's
    /// registers.
    fn tuple_init_items(&mut self, n: Option<usize>, init: &Expr) -> Option<Vec<Operand>> {
        let Expr::VecLit(items, None) = init else {
            return None;
        };
        (Some(items.len()) == n).then_some(())?;
        let om = self.mark();
        let ops: Vec<Operand> = items.iter().map(|x| self.operand(x, true)).collect();
        self.reset(om);
        Some(ops)
    }

    /// The registers of the last `n` locals bound.
    fn last_locals(&mut self, n: usize) -> Arc<[usize]> {
        let locals = &self.scope().locals;
        Arc::from(&locals[locals.len() - n..])
    }

    /// `src` compiled with its `recur`s writing `regs` (when given)
    /// instead of the enclosing target's.
    fn compile_recurring_to(&mut self, src: &[Expr], regs: Option<&Arc<[usize]>>) -> Vec<Exec> {
        let outer = regs.map(|r| std::mem::replace(&mut self.scope().recur, Arc::clone(r)));
        let body = self.compile_all(src);
        if let Some(r) = outer {
            self.scope().recur = r;
        }
        body
    }

    /// Fuse `(reduce f init (map fn coll))` over a one-arg
    /// anonymous fn literal: the walk runs the coll directly (no
    /// map thunk between the reduce and its realization), the
    /// body runs in the caller's frame per item, and the running
    /// value threads through registers. The two-arg form seeds
    /// from the first mapped item (calling `f` on empty, like the
    /// native). The `f` evaluates first and must prepare at run
    /// time (anything else runs the ordinary call, with no double
    /// evaluation: only the pure `f` read repeats). A `reduced`
    /// step stops the walk with its value, like the native. Same
    /// fn-shape rules as [`Self::try_mapv_inline`].
    fn try_reduce_fold_map(&mut self, call: &DirectCall) -> Option<Exec> {
        let (f, init, mapcoll, map, elem_pat, arity_body) = reduce_fold_map_shape(call)?;
        let site = crate::vm_ops::Site::new(site_of(call));
        let map_site = crate::vm_ops::Site::new(site_of(map));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let (fbase, ftotal) = {
            let scope = self.scope();
            (scope.base + scope.locals.len(), pattern_count(elem_pat))
        };
        let frozen = self.frozen_enclosing(arity_body, &[elem_pat], ftotal, fbase);
        let om = self.mark();
        // The `f` read never moves: the fallback re-reads it when
        // the value check fails (a moved local would read nil).
        let add_op = self.operand(f, false);
        self.reset(om);
        let om = self.mark();
        let acc_op = init.map(|init| self.operand(init, true));
        self.reset(om);
        let om = self.mark();
        let coll_op = self.operand(mapcoll, true);
        self.reset(om);
        let base = self.visible();
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let elem = self.bind_inline_param(elem_pat);
        let nlocals = self.visible() - base;
        self.scope().last = crate::vm_live::last_uses(arity_body, base, base + nlocals);
        let body = self.compile_all(arity_body);
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        let bind = elem.bind;
        let raw = elem.raw;
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) || !map_site.valid(ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let add_val = add_op.eval(ev, f)?;
            let prep = match Prepared::of(&add_val, 2) {
                Some(prep) => prep,
                _ => return fallback(ev, f),
            };
            let acc_val = match &acc_op {
                Some(op) => Some(op.eval(ev, f)?),
                None => None,
            };
            let cur = coll_op.eval(ev, f)?;
            reduce_fold_walk(
                ev, f, span, cur, acc_val, raw, &bind, &body, &prep, &add_val,
            )
        }))
    }

    /// Search `(some (fn [[a ...]] bool) coll)` with a boolean
    /// combination of comparisons over parts, outer locals,
    /// literals, and outer `(nth v k)`: entries destructure
    /// directly and the test evaluates without calls per item.
    /// Anything declined runs the ordinary call.
    fn try_some_compare(&mut self, call: &DirectCall) -> Option<Exec> {
        let base = self.visible();
        let (fun, coll, test, sites, parts) = some_compare_shape(call, base)?;
        let sites = shape_sites(&sites);
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let om = self.mark();
        let input = self.operand(coll, false);
        self.reset(om);
        let mut outers = Vec::new();
        let mut nths = Vec::new();
        let resolved = cmp_resolve(&test, &mut outers, &mut nths, self)?;
        let flat_static = some_cmp_flat(&resolved, parts);
        let (fun_op, _) = self.compile_closure(&call.args[0], fun);
        self.reset(mark);
        #[cfg(test)]
        SOME_COMPARE_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            // The collection first (effect order); computed
            // forms evaluate once into `cc`, and the walk below
            // borrows it (or the frame) in place.
            let cc = input.computed(ev, f)?;
            let kk = match some_cmp_keys(ev, f, &nths)? {
                CmpKeys::Keys(kk) => kk,
                CmpKeys::Fallback => return fallback(ev, f),
                CmpKeys::Closure => {
                    let cur = input.read(f, cc.as_ref()).clone();
                    return some_cmp_closure(ev, f, span, &fun_op, cur);
                }
            };
            let cur = input.read(f, cc.as_ref());
            // Borrowed nth rows; the vectors stay in the frame.
            let mut rows: SmallVec<[CmpNth<'_>; 4]> = SmallVec::new();
            for (i, (vv, _)) in nths.iter().enumerate() {
                rows.push(CmpNth {
                    v: vv.get(f),
                    k: kk[i],
                });
            }
            // Per-call `Int` values for the static road (`None`
            // anywhere keeps the general road for every entry).
            let (ovals, nvals, ops) = match some_cmp_flats(&outers, &rows, f) {
                Some((ovals, nvals)) => (ovals, nvals, flat_static.as_ref()),
                None => (SmallVec::new(), SmallVec::new(), None),
            };
            some_cmp_walk(
                ev, f, span, cur, ops, parts, &resolved, &outers, &rows, &ovals, &nvals,
            )
        }))
    }

    /// Search `(some (fn [[a ...]] (= (subvec a-part 0 n)
    /// (subvec v2 0 n))) coll)` without allocating subvectors (see
    /// [`some_prefix_shape`]): the destructure reads inline per
    /// entry and prefixes compare directly, stopping at the first
    /// hit. Unequal or negative bounds, or anything the kernel
    /// declines, run the ordinary call over the evaluated `coll`.
    fn try_some_prefix(&mut self, call: &DirectCall) -> Option<Exec> {
        kernels_on().then_some(())?;
        let shape = some_prefix_shape(call, self.visible())?;
        let sites = shape
            .sites
            .map(|call| crate::vm_ops::Site::new(site_of(call)));
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let ops = SomePrefixOps {
            pred: self.lone_operand(shape.pred, false),
            input: self.lone_operand(shape.coll, self.input_may_move(shape.coll, shape.pred)),
            v2: self.lone_operand(shape.v2, false),
            n1: self.lone_operand(shape.n1, false),
            n2: self.lone_operand(shape.n2, false),
            site: site_of(call),
            span: call.span,
            parts: shape.parts,
            part: shape.part,
        };
        self.reset(mark);
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            some_prefix_exec(ev, f, &ops)
        }))
    }

    /// Whether a fused call may move its input local at its last
    /// use: not when `pred`, which the fusion evaluates after the
    /// input (source order has it first), may read that local.
    fn input_may_move(&self, input: &Expr, pred: &Expr) -> bool {
        !matches!(input, Expr::Local(j) if crate::vm_live::may_read(pred, 0, self.visible(), *j))
    }

    /// An operand compiled on its own (its scratch registers free
    /// again after).
    fn lone_operand(&mut self, expr: &Expr, may_move: bool) -> Operand {
        let om = self.mark();
        let op = self.operand(expr, may_move);
        self.reset(om);
        op
    }

    /// Search `(some (fn [[k v]] (when (= (:kw v) x) k))
    /// coll)` over a map without allocating entries: the walk
    /// borrows keys and values in map order, looks the keyword up
    /// inline, and answers the first key whose value equals the
    /// hoisted local or literal. Anything else runs the ordinary
    /// call (a non-map collection, a non-map value, or a pair
    /// `=` would compare across types or through user code).
    fn try_some_map_kv(&mut self, call: &DirectCall) -> Option<Exec> {
        let base = self.visible();
        let (coll, eq, kw, x_expr) = some_map_kv_shape(call, base)?;
        outer_operand(x_expr, base).then_some(())?;
        let x_ip = self.in_place(x_expr)?;
        let site = site_of(call);
        let sites: Vec<crate::vm_ops::Site> = [call, eq]
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .into_iter()
            .collect();
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let om = self.mark();
        let pred_op = self.operand(&call.args[0], false);
        self.reset(om);
        let om = self.mark();
        let input = self.operand(coll, self.input_may_move(coll, &call.args[0]));
        self.reset(om);
        self.reset(mark);
        let kw_val = Value::Keyword(kw);
        #[cfg(test)]
        SOME_MAP_KV_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            let coll = input.eval(ev, f)?;
            let pre = std::slice::from_ref(&pred_op);
            let Value::Map(m) = &coll else {
                return call_seeded(ev, f, &site, pre, [coll]);
            };
            let x = x_ip.get(f).clone();
            match ev.with_native_span(span, |_| some_map_kv_walk(m, &kw_val, &x)) {
                KvOut::Hit(k) => Ok(k),
                KvOut::Miss => Ok(Value::Nil),
                KvOut::Decline => call_seeded(ev, f, &site, pre, [coll]),
            }
        }))
    }

    /// Map `(mapv (fn [[k v]] (str part ...)) coll)` over a map
    /// without allocating entries: the walk borrows keys and
    /// values in map order and pushes each part — the key, the
    /// value, a `(:kw v)` lookup, or a hoisted local or literal —
    /// through the same `str` builder. Anything else runs the
    /// ordinary call (a non-map collection or a non-map value
    /// under a keyword part).
    fn try_mapv_map_str(&mut self, call: &DirectCall) -> Option<Exec> {
        let (coll, str_call) = mapv_map_str_shape(call)?;
        let base = self.visible();
        let (parts, hoists, has_kw) = mapv_map_str_parts(self, &str_call.args, base)?;
        let sites: Vec<crate::vm_ops::Site> = [call, str_call]
            .map(|c| crate::vm_ops::Site::new(site_of(c)))
            .into_iter()
            .collect();
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let site = site_of(call);
        let mark = self.mark();
        let om = self.mark();
        let f_op = self.operand(&call.args[0], false);
        self.reset(om);
        let om = self.mark();
        let input = self.operand(coll, self.input_may_move(coll, &call.args[0]));
        self.reset(om);
        self.reset(mark);
        #[cfg(test)]
        MAPV_MAP_STR_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            let coll = input.eval(ev, f)?;
            let pre = std::slice::from_ref(&f_op);
            let Value::Map(m) = &coll else {
                return call_seeded(ev, f, &site, pre, [coll]);
            };
            let hoisted: Vec<Value> = hoists.iter().map(|ip| ip.get(f).clone()).collect();
            match mapv_map_str_walk(ev, span, m, &parts, &hoisted, has_kw)? {
                Some(v) => Ok(v),
                None => call_seeded(ev, f, &site, pre, [coll]),
            }
        }))
    }

    /// Inline `(some pred coll)` over a one-arg anonymous fn
    /// literal: the body runs in the caller's frame per item,
    /// returning the first truthy value (no call per element).
    /// Same shape rules as [`Self::try_mapv_inline`].
    fn try_some_inline(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([pred, coll], Some("some")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
        else {
            return None;
        };
        let (fun, arity) = anon_fn_arity(pred)?;
        let [elem_pat] = arity.fixed.as_slice() else {
            return None;
        };
        let (inlineable, has_call) = mapv_inlineable_strict(&arity.body);
        if !inlineable {
            return None;
        }
        let tiered = has_call && matches!(elem_pat, Pattern::Symbol(_));
        let site = crate::vm_ops::Site::new(site_of(call));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let (fbase, ftotal) = {
            let scope = self.scope();
            (scope.base + scope.locals.len(), pattern_count(elem_pat))
        };
        let frozen = self.frozen_enclosing(&arity.body, &[elem_pat], ftotal, fbase);
        let om = self.mark();
        let input = self.operand(coll, true);
        self.reset(om);
        let base = self.visible();
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let tier_kit: Option<(Operand, Arc<CompiledFun>, Arc<InlineTier>)> = tiered.then(|| {
            let (fun_exec, fun) = self.compile_closure(pred, fun);
            (
                Operand::Exec(fun_exec),
                fun,
                Arc::new(InlineTier::default()),
            )
        });
        let elem = self.bind_inline_param(elem_pat);
        let nlocals = self.visible() - base;
        self.scope().last = crate::vm_live::last_uses(&arity.body, base, base + nlocals);
        let body = self.compile_all(&arity.body);
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        let bind = elem.bind;
        let raw = elem.raw;
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let cur = input.eval(ev, f)?;
            if let Some(out) =
                inline_tier_up(ev, f, span, &tier_kit, &cur, crate::seqs::native_some_owned)
            {
                return out;
            }
            some_walk(ev, f, span, cur, raw, &bind, &body)
        }))
    }

    /// Inline `(every? pred coll)` over a one-arg anonymous fn
    /// literal: the body runs in the caller's frame per item,
    /// stopping false at the first falsy value. Same shape rules
    /// as [`Self::try_some_inline`].
    fn try_every_inline(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([pred, coll], Some("every?")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
        else {
            return None;
        };
        let (fun, arity) = anon_fn_arity(pred)?;
        let [elem_pat] = arity.fixed.as_slice() else {
            return None;
        };
        let (inlineable, has_call) = mapv_inlineable_strict(&arity.body);
        if !inlineable {
            return None;
        }
        let tiered = has_call && matches!(elem_pat, Pattern::Symbol(_));
        let site = crate::vm_ops::Site::new(site_of(call));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let (fbase, ftotal) = {
            let scope = self.scope();
            (scope.base + scope.locals.len(), pattern_count(elem_pat))
        };
        let frozen = self.frozen_enclosing(&arity.body, &[elem_pat], ftotal, fbase);
        let om = self.mark();
        let input = self.operand(coll, true);
        self.reset(om);
        let base = self.visible();
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let tier_kit: Option<(Operand, Arc<CompiledFun>, Arc<InlineTier>)> = tiered.then(|| {
            let (fun_exec, fun) = self.compile_closure(pred, fun);
            (
                Operand::Exec(fun_exec),
                fun,
                Arc::new(InlineTier::default()),
            )
        });
        let elem = self.bind_inline_param(elem_pat);
        let nlocals = self.visible() - base;
        self.scope().last = crate::vm_live::last_uses(&arity.body, base, base + nlocals);
        let body = self.compile_all(&arity.body);
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        let bind = elem.bind;
        let raw = elem.raw;
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let cur = input.eval(ev, f)?;
            if let Some(out) = inline_tier_up(
                ev,
                f,
                span,
                &tier_kit,
                &cur,
                crate::seqs::native_every_p_owned,
            ) {
                return out;
            }
            every_walk(ev, f, span, cur, raw, &bind, &body)
        }))
    }

    /// Inline `(count (filter (fn [x] (= x E)) coll))` with pure
    /// closed `E`: `E` evaluates once, lazily on the first item (an
    /// empty coll never evaluates it, like the source), and a char
    /// `E` counts by direct comparison. Anything else runs the
    /// count-filter road over the same value.
    fn try_count_eq(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([filtered], Some("count")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
        else {
            return None;
        };
        let filter = core_call(filtered, "filter", 2)?;
        // Two args: `core_call` pinned the arity.
        let (pred, coll) = (&filter.args[0], &filter.args[1]);
        let arity = fn_arity_shape(pred)?;
        let [elem_pat] = arity.fixed.as_slice() else {
            return None;
        };
        let total = pattern_count(elem_pat);
        let (sbase, regs) = {
            let scope = self.scope();
            (scope.base, scope.locals.clone())
        };
        let base = sbase + regs.len();
        let [eq] = arity.body.as_slice() else {
            return None;
        };
        let eq_call = core_call(eq, "=", 2)?;
        // Two args: `core_call` pinned the arity.
        let (x_expr, e_expr) = count_eq_sides(&eq_call.args[0], &eq_call.args[1], base, total)?;
        let sites = [call, filter, eq_call].map(|call| crate::vm_ops::Site::new(site_of(call)));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let frozen = self.frozen_enclosing(&arity.body, &[elem_pat], total, base);
        let om = self.mark();
        let input = self.operand(coll, true);
        self.reset(om);
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let elem = self.bind_inline_param(elem_pat);
        let nlocals = self.visible() - base;
        self.scope().last = crate::vm_live::last_uses(&arity.body, base, base + nlocals);
        let body = self.compile_all(&arity.body);
        let e_op = self.operand(e_expr, false);
        let x_ip = self.in_place(x_expr)?;
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        let bind = elem.bind;
        let raw = elem.raw;
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let cur = input.eval(ev, f)?;
            ev.with_native_span(span, |ev| {
                let n = count_eq_walk(ev, f, cur, raw, bind.as_ref(), &x_ip, &e_op, &body)
                    .map_err(|e| ev.throw(e))? as i64;
                Ok(Value::Int(n))
            })
        }))
    }

    /// Inline `(count (filter pred coll))` over a one-arg anonymous
    /// fn literal: the body runs in the caller's frame per item and
    /// truthy values count, with no filtered seq between. Same shape
    /// rules as [`Self::try_some_inline`]; the native road always
    /// builds the intermediate seq, so no tier-up.
    fn try_count_filter(&mut self, call: &DirectCall) -> Option<Exec> {
        let (filter, elem_pat, coll, arity_body) = count_filter_shape(call)?;
        let sites = [call, filter].map(|call| crate::vm_ops::Site::new(site_of(call)));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let (sbase, regs) = {
            let scope = self.scope();
            (scope.base, scope.locals.clone())
        };
        let base = sbase + regs.len();
        let total = pattern_count(elem_pat);
        let frozen = self.frozen_enclosing(arity_body, &[elem_pat], total, base);
        let om = self.mark();
        let input = self.operand(coll, true);
        self.reset(om);
        let base = self.visible();
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let elem = self.bind_inline_param(elem_pat);
        let nlocals = self.visible() - base;
        self.scope().last = crate::vm_live::last_uses(arity_body, base, base + nlocals);
        let body = self.compile_all(arity_body);
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        let bind = elem.bind;
        let raw = elem.raw;
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let cur = input.eval(ev, f)?;
            ev.with_native_span(span, |ev| {
                Ok(Value::Int(
                    count_filter_walk(ev, f, cur, raw, bind.as_ref(), &body)
                        .map_err(|e| ev.throw(e))? as i64,
                ))
            })
        }))
    }

    /// Fuse a RED-gateway reduce (see [`redgw_shape`]): the
    /// driver's callee globals resolve at run time and shape-check
    /// against the current roots, so redefs and `with-redefs` stay
    /// ordinary; validated integers walk the native advance/arrive
    /// machine, and anything else runs the ordinary reduce over the
    /// evaluated values.
    fn try_redgw_reduce(&mut self, call: &DirectCall) -> Option<Exec> {
        kernels_on().then_some(())?;
        let shape = redgw_shape(call)?;
        let red_site = crate::vm_ops::Site::new(site_of(call));
        let conj_site = crate::vm_ops::Site::new(shape.conj);
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let f_op = self.operand(&call.args[0], true);
        let acc_op = self.operand(&call.args[1], true);
        let coll_op = self.operand(&call.args[2], true);
        self.reset(mark);
        let advance_var = shape.advance_var;
        let arrive_var = shape.arrive_var;
        #[cfg(test)]
        REDGW_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !red_site.valid(ev) || !conj_site.valid(ev) {
                return fallback(ev, f);
            }
            let Some(match_) = redgw_match_callees(ev, &advance_var, &arrive_var) else {
                return fallback(ev, f);
            };
            if !sites_ok(&match_.sites, ev) {
                return fallback(ev, f);
            }
            let fv = f_op.eval(ev, f)?;
            let acc = acc_op.eval(ev, f)?;
            let coll = coll_op.eval(ev, f)?;
            redgw_run(ev, span, match_, fv, acc, coll)
        }))
    }

    /// Fuse `(update coll k f x)` over unboxed arithmetic: take
    /// the old value once, apply a native arithmetic `f` inline,
    /// and assoc back — no general call per update. A missing key,
    /// unboxed-miss operands, or a non-arithmetic `f` runs the
    /// native's own tail (general call plus assoc) on the
    /// evaluated values; a rebound `update` runs the ordinary
    /// call.
    fn try_update_arith(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([coll, k, f, x], Some("update")) =
            (call.args.as_slice(), crate::vm_ops::core_name(call))
        else {
            return None;
        };
        let site = crate::vm_ops::Site::new(site_of(call));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let m_op = self.operand(coll, true);
        let k_op = self.operand(k, true);
        let f_op = self.operand(f, true);
        let x_op = self.operand(x, true);
        self.reset(mark);
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) {
                return fallback(ev, f);
            }
            // Like `upd_native`: a computed coll evaluates first,
            // a local coll moves out last (see `Walk::update`).
            let computed_first = matches!(m_op, Operand::Exec(_));
            let mut m = if computed_first {
                m_op.eval(ev, f)?
            } else {
                Value::Nil
            };
            let k = k_op.eval(ev, f)?;
            let fv = f_op.eval(ev, f)?;
            let x = x_op.eval(ev, f)?;
            if !computed_first {
                m = m_op.eval(ev, f)?;
            }
            ev.with_native_span(span, |ev| update_arith_apply(ev, m, &k, &fv, x))
        }))
    }

    /// Fuse `(update-in coll [k ...] f)` and `(update-in coll [k ...] f
    /// x)` over a short vector-literal path (#277): the keys evaluate as
    /// operands (no path vector built or stepped), each level takes its
    /// child out of an owned parent (unique nests update in place), and
    /// a native arithmetic `f` applies inline at the leaf, else the
    /// general call. Evaluation order is the call's (see
    /// `try_update_arith`); a rebound `update-in` runs the ordinary call.
    fn try_update_in_arith(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([coll, Expr::VecLit(path, None), f, rest @ ..], Some("update-in")) =
            (call.args.as_slice(), crate::vm_ops::core_name(call))
        else {
            return None;
        };
        if path.is_empty() || path.len() > 4 || rest.len() > 1 {
            return None;
        }
        let site = crate::vm_ops::Site::new(site_of(call));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let ops = UpdateInOps {
            coll: self.operand(coll, true),
            keys: path.iter().map(|k| self.operand(k, true)).collect(),
            f: self.operand(f, true),
            x: rest.first().map(|x| self.operand(x, true)),
        };
        self.reset(mark);
        Some(Box::new(move |ev, f| {
            if !site.valid(ev) {
                return fallback(ev, f);
            }
            let (m, ks, fv, x) = ops.eval(ev, f)?;
            ev.with_native_span(span, |ev| update_in_arith_apply(ev, m, &ks, &fv, x))
        }))
    }

    /// Fuse `(count (for [i r1 j r2] ...))` over a two-level
    /// comprehension: the walk indexes both levels directly (no
    /// lazy cells between the `for` and its realization), the
    /// inner body runs in the caller's frame per item, and
    /// `:when` stages filter by the skip identity. Anything else
    /// counts the evaluated comprehension normally.
    /// Freeze-plan for a for-nest's inlined params (see
    /// `try_for_count`, `try_for_reduce`): enclosing reads of the
    /// inner body and coll outside both patterns.
    fn frozen_nest(
        &mut self,
        inner_body: &[Expr],
        outer_pat: &Pattern,
        inner_pat: &Pattern,
        inner_coll: &Expr,
    ) -> Vec<(usize, usize, usize)> {
        let (sbase, regs) = {
            let scope = self.scope();
            (scope.base, scope.locals.clone())
        };
        let base = sbase + regs.len();
        let pats = [outer_pat, inner_pat];
        let total: usize = pats.iter().map(|p| pattern_count(p)).sum();
        let mut reads = crate::vm_live::free_enclosing(inner_body, &pats, total, base);
        reads.extend(crate::vm_live::free_enclosing(
            std::slice::from_ref(inner_coll),
            &[],
            0,
            base,
        ));
        reads.sort_unstable();
        reads.dedup();
        reads
            .into_iter()
            .filter(|lex| *lex >= sbase)
            .map(|lex| (lex, regs[lex - sbase], self.alloc()))
            .collect()
    }

    fn try_for_count(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([coll], Some("count")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
            return None;
        };
        let nest = for_nest_shape(coll)?;
        let sites = nest_sites([call, nest.mapcat, nest.inner]);
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let om = self.mark();
        let for_op = self.operand(coll, true);
        self.reset(om);
        let base = self.visible();
        let frozen = self.frozen_nest(
            nest.inner_body,
            nest.outer_pat,
            nest.inner_pat,
            nest.inner_coll,
        );
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let outer = self.bind_inline_param(nest.outer_pat);
        let om = self.mark();
        let inner_coll_op = self.operand(nest.inner_coll, false);
        self.reset(om);
        let inner = self.bind_inline_param(nest.inner_pat);
        let nlocals = self.visible() - base;
        let live_body = nest_live_body(nest.inner_body, nest.outer_pat, base);
        self.scope().last = crate::vm_live::last_uses(&live_body, base, base + nlocals);
        let body = self.compile_all(nest.inner_body);
        let skip_op = nest.skip.map(|skip| self.operand(skip, true));
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let for_val = for_op.eval(ev, f)?;
            let skip_val = match &skip_op {
                Some(op) => Some(op.eval(ev, f)?),
                None => None,
            };
            let outer_walk =
                match crate::lazy::for_nest_outer(&for_val).and_then(|r1| for_input(&r1)) {
                    Some(walk) => walk,
                    None => {
                        return ev.with_native_span(span, |ev| {
                            Ok(Value::Int(
                                crate::coll::count_of(ev, &for_val).map_err(|e| ev.throw(e))?,
                            ))
                        });
                    }
                };
            for_count_walk(
                ev,
                f,
                span,
                &outer_walk,
                outer.raw,
                &outer.bind,
                &inner_coll_op,
                inner.raw,
                &inner.bind,
                &body,
                &skip_val,
            )
        }))
    }

    /// Fuse `(reduce f init (for [i r1 j r2] ...))` over a
    /// two-level comprehension: the walk indexes both levels
    /// directly, the inner body runs in the caller's frame per
    /// item, and each emitted item combines through `f` (the
    /// two-arg form seeds from the first item, like the native).
    /// Anything else reduces the evaluated comprehension
    /// normally.
    fn try_for_reduce(&mut self, call: &DirectCall) -> Option<Exec> {
        let (f, init, for_form, nest) = for_reduce_shape(call)?;
        let sites = nest_sites([call, nest.mapcat, nest.inner]);
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let om = self.mark();
        let f_op = self.operand(f, true);
        self.reset(om);
        let om = self.mark();
        let acc_op = init.map(|init| self.operand(init, true));
        self.reset(om);
        let om = self.mark();
        let for_op = self.operand(for_form, true);
        self.reset(om);
        let base = self.visible();
        let frozen = self.frozen_nest(
            nest.inner_body,
            nest.outer_pat,
            nest.inner_pat,
            nest.inner_coll,
        );
        let saved = std::mem::take(&mut self.scope().last);
        self.freeze_enclosing(&frozen);
        let outer = self.bind_inline_param(nest.outer_pat);
        let om = self.mark();
        let inner_coll_op = self.operand(nest.inner_coll, false);
        self.reset(om);
        let inner = self.bind_inline_param(nest.inner_pat);
        let nlocals = self.visible() - base;
        let live_body = nest_live_body(nest.inner_body, nest.outer_pat, base);
        self.scope().last = crate::vm_live::last_uses(&live_body, base, base + nlocals);
        let body = self.compile_all(nest.inner_body);
        let skip_op = nest.skip.map(|skip| self.operand(skip, true));
        self.unfreeze_enclosing(&frozen);
        self.scope().last = saved;
        self.reset(mark);
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            freeze_regs(f, &frozen);
            let f_val = f_op.eval(ev, f)?;
            let acc_val = eval_opt_operand(&acc_op, ev, f)?;
            let for_val = for_op.eval(ev, f)?;
            let outer_walk =
                match crate::lazy::for_nest_outer(&for_val).and_then(|r1| for_input(&r1)) {
                    Some(walk) => walk,
                    None => {
                        return for_reduce_native(ev, span, f_val, acc_val, for_val);
                    }
                };
            let skip_val = eval_opt_operand(&skip_op, ev, f)?;
            let prep = Prepared::of(&f_val, 2);
            for_reduce_walk(
                ev,
                f,
                span,
                &outer_walk,
                outer.raw,
                &outer.bind,
                &inner_coll_op,
                inner.raw,
                &inner.bind,
                &body,
                &skip_val,
                acc_val,
                &prep,
                &f_val,
            )
        }))
    }

    /// Print `(doseq [x coll] (print (str part ...)))` without the
    /// per-item closure call: the walk borrows items in order and
    /// pushes each part — the item or a hoisted local or literal —
    /// through the same `str` builder into a reused line buffer,
    /// printed line by line like the ordinary calls (same bytes,
    /// same order, same partial output on error). Anything else
    /// runs the ordinary call.
    fn try_doseq_print(&mut self, call: &DirectCall) -> Option<Exec> {
        let (coll, map, print, arg) = doseq_print_shape(call)?;
        let base = self.visible();
        let (parts, str_call) = doseq_print_parts(self, arg, base)?;
        let by_str = str_call.is_some();
        let mut site_calls: Vec<&DirectCall> = vec![call, map, print];
        if let Some(str) = str_call {
            site_calls.push(str);
        }
        let sites = shape_sites_ref(&site_calls);
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let mark = self.mark();
        let om = self.mark();
        let input = self.operand(coll, true);
        self.reset(om);
        self.reset(mark);
        #[cfg(test)]
        DOSEQ_PRINT_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Box::new(move |ev, f| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, f);
            }
            let coll = input.eval(ev, f)?;
            let hov = doseq_hov(f, &parts);
            let hov = by_str.then_some(hov.as_slice());
            ev.with_native_span(span, |ev| doseq_print_rows(ev, coll, hov))
        }))
    }

    /// Fuse `(conj (disj h k) v)` over sorted sets into one
    /// removal plus one insertion (see
    /// [`crate::vm_ops::conj_disj_code`]): `h` a local or literal
    /// (moved when last-used), `k` and `v` pure. Anything else
    /// compiles the ordinary direct call.
    fn try_conj_disj(&mut self, call: &DirectCall) -> Option<Exec> {
        let (disj, h, k, v) = conj_disj_shape(call)?;
        self.in_place(h)?;
        let hp = self.operand(h, true);
        let restore = match &hp {
            Operand::Loc(Loc::Reg(r), true) => Some(*r),
            _ => None,
        };
        let k = self.pure_src(k)?;
        let v = self.pure_src(v)?;
        let sites = [call, disj].map(|c| crate::vm_ops::Site::new(site_of(c)));
        let generic = self.compile_direct_plain(call);
        Some(crate::vm_ops::conj_disj_code(
            sites, hp, k, v, restore, generic,
        ))
    }

    /// Run `(Math/pow x y)` over doubles without the static
    /// dispatch: the same `powf` the general call runs. Anything
    /// else (a rebound `__static*`, non-doubles) re-resolves and
    /// runs the ordinary call, which keeps coercions and errors.
    fn try_static_pow(&mut self, head: &Expr, args: &[Expr], span: Span) -> Option<Exec> {
        let (var, fqn, member, x, y) = static_pow_shape(head, args)?;
        let x = self.operand(x, true);
        let y = self.operand(y, true);
        let site = next_site();
        let var = var.clone();
        let fallback = self.compile_general_invoke(head, args, span);
        Some(Box::new(move |ev, f| {
            if !ev.group_valid(site, |ev| is_native_static(ev, &var)) {
                return fallback(ev, f);
            }
            let a = x.eval(ev, f)?;
            let b = y.eval(ev, f)?;
            if let (Value::Double(x), Value::Double(y)) = (&a, &b) {
                return Ok(Value::Double(crate::classemu::math_pow(*x, *y)));
            }
            let callee = ev.deref_var_cached(var.id, &var.sym);
            let mut values: SmallVec<[Value; 4]> = SmallVec::new();
            values.push(fqn.clone());
            values.push(member.clone());
            values.push(a);
            values.push(b);
            ev.invoke_args(&callee, values, span)
        }))
    }

    /// Run `(Math/abs x)` over ints and doubles without the static
    /// dispatch (wrapping, like the JVM). Anything else (a rebound
    /// `__static*`, other types) re-resolves and runs the ordinary
    /// call, which keeps overloads and errors.
    fn try_static_abs(&mut self, head: &Expr, args: &[Expr], span: Span) -> Option<Exec> {
        let (var, fqn, member, x) = static_abs_shape(head, args)?;
        let x = self.operand(x, true);
        let site = next_site();
        let var = var.clone();
        let fallback = self.compile_general_invoke(head, args, span);
        Some(Box::new(move |ev, f| {
            if !ev.group_valid(site, |ev| is_native_static(ev, &var)) {
                return fallback(ev, f);
            }
            let a = x.eval(ev, f)?;
            match &a {
                Value::Int(n) => return Ok(Value::Int(n.wrapping_abs())),
                Value::Double(x) => return Ok(Value::Double(x.abs())),
                _ => {}
            }
            let callee = ev.deref_var_cached(var.id, &var.sym);
            let mut values: SmallVec<[Value; 4]> = SmallVec::new();
            values.push(fqn.clone());
            values.push(member.clone());
            values.push(a);
            ev.invoke_args(&callee, values, span)
        }))
    }

    /// Fuse the reads of `(nth coll (peek stack))` when both operands
    /// are already available and both core vars still hold their natives.
    fn try_nth_peek(&mut self, call: &DirectCall) -> Option<Exec> {
        let ([coll, index], Some("nth")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
        else {
            return None;
        };
        let peek = core_call(index, "peek", 1)?;
        let coll = self.in_place(coll)?;
        let stack = self.in_place(&peek.args[0])?;
        let site = next_site();
        let sites = [call, peek].map(|c| crate::vm_ops::Site::new(site_of(c)));
        let fallback = self.compile_direct_plain(call);
        Some(Box::new(move |ev, frame| {
            use crate::vm_ops::{Nth, Op1, Op2, Peek};
            if ev.group_valid(site, |ev| sites_ok(&sites, ev)) {
                if let Some(value) =
                    Peek::apply(stack.get(frame)).and_then(|idx| Nth::apply(coll.get(frame), &idx))
                {
                    return Ok(value);
                }
            }
            fallback(ev, frame)
        }))
    }

    fn try_trim_vector_tail(&mut self, call: &DirectCall) -> Option<Exec> {
        let (predicate, input, calls) = trim_vector_tail_shape(call)?;
        let sites = calls.map(|call| crate::vm_ops::Site::new(site_of(call)));
        let outer_span = calls[1].span;
        let fallback = self.compile_direct_plain(call);
        let predicate = self.operand(predicate, false);
        let input = self.operand(input, false);
        Some(Box::new(move |ev, frame| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, frame);
            }
            let Value::Vector(vector) = input.read(frame, None) else {
                return fallback(ev, frame);
            };
            let vector = vector.clone();
            let predicate = predicate.eval(ev, frame)?;
            ev.with_native_span(outer_span, |ev| {
                crate::lazy::trim_vector_tail(ev, &predicate, &vector).map(Value::Vector)
            })
        }))
    }

    fn try_reduce_reversed(&mut self, call: &DirectCall) -> Option<Exec> {
        let [f, init, reverse] = call.args.as_slice() else {
            return None;
        };
        if crate::vm_ops::core_name(call) != Some("reduce") {
            return None;
        }
        let reverse = core_call(reverse, "reverse", 1)?;
        let input = &reverse.args[0];
        // These forms can evaluate without changing either native's
        // root between the operator reads.
        if !matches!(f, Expr::Fn(_) | Expr::Local(_))
            || !matches!(init, Expr::Local(_) | Expr::Literal(_))
            || !matches!(input, Expr::Local(_) | Expr::Literal(_))
        {
            return None;
        }
        let sites = [call, reverse].map(|call| crate::vm_ops::Site::new(site_of(call)));
        let span = call.span;
        let fallback = self.compile_direct_plain(call);
        let f = self.operand(f, false);
        let init = self.operand(init, true);
        let input = self.operand(input, false);
        Some(Box::new(move |ev, frame| {
            if !sites_ok(&sites, ev) {
                return fallback(ev, frame);
            }
            let Value::Vector(input) = input.read(frame, None) else {
                return fallback(ev, frame);
            };
            let input = input.clone();
            let f = f.eval(ev, frame)?;
            let init = init.eval(ev, frame)?;
            ev.with_native_span(span, |ev| {
                crate::seqs::reduce_reversed_vector(ev, &f, init, &input).map_err(|e| ev.throw(e))
            })
        }))
    }

    fn compile_direct_plain(&mut self, call: &DirectCall) -> Exec {
        if let Some(code) = self.try_get_in_literal(call) {
            return code;
        }
        if let Some(code) = self.try_assoc_in_literal(call) {
            return code;
        }
        if let Some(ctor) = crate::vm_ops::value_ctor(call) {
            let ops = self.in_place_operands(call);
            return ctor.code(site_of(call), ops);
        }
        let site = site_of(call);
        if let Some(ctor) = crate::vm_ops::update_ctor(call) {
            let ops: Vec<Operand> = call.args.iter().map(|a| self.operand(a, true)).collect();
            return crate::vm_ops::update_code(ctor, site, ops);
        }
        let ops: Vec<Operand> = call.args.iter().map(|a| self.operand(a, true)).collect();
        direct_general(site, ops)
    }

    /// A core `get-in` over a short vector-literal path (#277, see
    /// [`crate::vm_ops::get_in_literal`]).
    fn try_get_in_literal(&mut self, call: &DirectCall) -> Option<Exec> {
        if crate::vm_ops::core_name(call)? != "get-in" {
            return None;
        }
        let (coll, path, nf) = match call.args.as_slice() {
            [coll, Expr::VecLit(path, None)] => (coll, path, None),
            [coll, Expr::VecLit(path, None), nf] => (coll, path, Some(nf)),
            _ => return None,
        };
        if path.is_empty() || path.len() > 4 {
            return None;
        }
        if let (None, [row, col]) = (nf, path.as_slice()) {
            if [coll, row, col]
                .iter()
                .all(|expr| matches!(expr, Expr::Literal(_) | Expr::Local(_)))
                && !self.is_last(coll)
            {
                return Some(crate::vm_ops::get_in_pair(
                    site_of(call),
                    self.operand(coll, false),
                    self.operand(row, false),
                    self.operand(col, false),
                ));
            }
        }
        let coll = self.compile(coll);
        let keys = self.compile_all(path);
        let nf = nf.map(|e| self.compile(e));
        Some(crate::vm_ops::get_in_literal(site_of(call), coll, keys, nf))
    }

    /// A core `assoc-in` over a short vector-literal path (#277, see
    /// [`crate::vm_ops::assoc_in_literal`]).
    fn try_assoc_in_literal(&mut self, call: &DirectCall) -> Option<Exec> {
        if crate::vm_ops::core_name(call)? != "assoc-in" {
            return None;
        }
        let [coll, Expr::VecLit(path, None), val] = call.args.as_slice() else {
            return None;
        };
        if path.is_empty() || path.len() > 4 {
            return None;
        }
        if let [row, col] = path.as_slice() {
            if [row, col]
                .iter()
                .all(|expr| matches!(expr, Expr::Literal(_) | Expr::Local(_)))
            {
                // A key naming the collection's own local stays on
                // the general literal path (which secures key values
                // before the take): the pair re-reads them after it.
                // Distinct live locals never share a slot, so only
                // the same local can alias.
                let keys_alias = match coll {
                    Expr::Local(c) => [row, col]
                        .iter()
                        .any(|k| matches!(k, Expr::Local(k) if k == c)),
                    _ => false,
                };
                if !keys_alias {
                    return Some(crate::vm_ops::assoc_in_pair(
                        site_of(call),
                        self.operand(coll, true),
                        self.operand(row, false),
                        self.operand(col, false),
                        self.compile(val),
                    ));
                }
            }
        }
        let coll = self.operand(coll, true);
        let keys = self.compile_all(path);
        let val = self.compile(val);
        Some(crate::vm_ops::assoc_in_literal(
            site_of(call),
            coll,
            keys,
            val,
        ))
    }

    fn compile_vec(&mut self, elems: &[Expr], meta: Option<Map>) -> Exec {
        if elems.is_empty() {
            let empty = Value::Vector(Vector::new_sync().with_meta(meta));
            return Box::new(move |_, _| Ok(empty.clone()));
        }
        let elems = self.compile_all(elems);
        Box::new(move |ev, f| {
            let mut out = Vec::with_capacity(elems.len());
            for e in &elems {
                out.push(e(ev, f)?);
            }
            let v = Vector::from_vec(out);
            // Metadata re-mints the identity: only a literal with any.
            Ok(Value::Vector(match &meta {
                Some(m) => v.with_meta(Some(m.clone())),
                None => v,
            }))
        })
    }

    fn compile_pairs(&mut self, pairs: &[(Expr, Expr)]) -> Vec<(Exec, Exec)> {
        pairs
            .iter()
            .map(|(k, v)| (self.compile(k), self.compile(v)))
            .collect()
    }

    fn compile_map(&mut self, pairs: &[(Expr, Expr)], meta: Option<Map>) -> Exec {
        if pairs.is_empty() {
            let empty = Value::Map(clj_value::new_map().with_meta(meta));
            return Box::new(move |_, _| Ok(empty.clone()));
        }
        let pairs = self.compile_pairs(pairs);
        Box::new(move |ev, f| {
            Ok(Value::Map(
                eval_pairs(ev, f, &pairs)?.with_meta(meta.clone()),
            ))
        })
    }

    fn compile_set(&mut self, elems: &[Expr], meta: Option<Map>) -> Exec {
        if elems.is_empty() {
            let empty = Value::Set(clj_value::new_set().with_meta(meta));
            return Box::new(move |_, _| Ok(empty.clone()));
        }
        let elems = self.compile_all(elems);
        Box::new(move |ev, f| {
            let mut out = clj_value::new_set();
            for e in &elems {
                let elem = e(ev, f)?;
                let elem = crate::lazy::realize_key(ev, &elem)?;
                out = out.insert(elem);
            }
            Ok(Value::Set(out.with_meta(meta.clone())))
        })
    }

    fn compile_def(
        &mut self,
        sym: &Symbol,
        doc: Option<String>,
        init: Option<&Expr>,
        meta: Option<&[(Expr, Expr)]>,
        span: Span,
    ) -> Exec {
        let meta = meta.map(|pairs| self.compile_pairs(pairs));
        let init = init.map(|e| self.compile(e));
        let sym = sym.clone();
        Box::new(move |ev, f| {
            let id = ev.def_begin(&sym);
            let value = match &init {
                Some(init) => Some(init(ev, f)?),
                None => None,
            };
            let name_meta = match &meta {
                Some(pairs) => Some(eval_pairs(ev, f, pairs)?),
                None => sym.meta().cloned(),
            };
            Ok(ev.def_finish(id, &sym, doc.clone(), value, name_meta, span))
        })
    }
}

/// A map literal's pairs, evaluated left to right (keys realized).
fn eval_pairs(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    pairs: &[(Exec, Exec)],
) -> Result<Map, Signal> {
    let mut out = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        let key = k(ev, f)?;
        let val = v(ev, f)?;
        let key = crate::lazy::realize_key(ev, &key)?;
        out.push((key, val));
    }
    Ok(Map::from_kvs_last_wins(out))
}

/// A compiled `try`: the body, `(class, register, handler)` per
/// `catch`, and the `finally` body.
struct TryCode {
    body: Exec,
    handlers: Vec<(String, usize, Exec)>,
    fin: Exec,
}

/// Run a `try` like the tree evaluator's: a panic unwinding through
/// the body still runs `finally`; a throw runs the first matching
/// handler (by class hierarchy) with the throwable in its register.
fn run_try(ev: &mut Evaluator, f: &mut Frame<'_>, code: &TryCode) -> Result<Value, Signal> {
    let result = match catch_unwind(AssertUnwindSafe(|| (code.body)(&mut *ev, &mut *f))) {
        Ok(result) => result,
        Err(payload) => {
            if let Err(signal @ Signal::Throw(_)) = (code.fin)(ev, f) {
                return Err(signal);
            }
            resume_unwind(payload);
        }
    };
    let thrown = match result {
        Ok(value) => {
            (code.fin)(ev, f)?;
            return Ok(value);
        }
        Err(signal) => crate::eval::try_thrown(signal).expect("recur cannot cross try"),
    };
    let handled = code
        .handlers
        .iter()
        .find(|(class, ..)| thrown.class.matches(class));
    let result = match handled {
        Some((_, r, handler)) => {
            f.regs[*r] = Value::Throwable(Arc::new(thrown));
            handler(ev, f)
        }
        None => Err(Signal::Throw(thrown)),
    };
    finish_try(ev, f, &code.fin, result)
}

/// `finally` after the handled (or rethrown) outcome: a throwing
/// `finally` masks the in-flight exception (probe29).
fn finish_try(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    fin: &Exec,
    result: Result<Value, Signal>,
) -> Result<Value, Signal> {
    match result {
        Ok(value) => {
            fin(ev, f)?;
            Ok(value)
        }
        Err(_) => match fin(ev, f) {
            Err(signal @ Signal::Throw(_)) => Err(signal),
            _ => result,
        },
    }
}

/// A one-arg `recur` (the empty signal says the register is
/// written; see `run_loop`).
fn recur1(r: usize, mut ops: Vec<Operand>) -> Exec {
    let a = ops.pop().expect("one arg");
    Box::new(move |ev, f| {
        let v = a.eval(ev, f)?;
        set_reg(&mut f.regs[r], v);
        Err(Signal::Recur(Vec::new()))
    })
}

/// A two-arg `recur` (every arg evaluates before any register is
/// written).
fn recur2([r0, r1]: [usize; 2], ops: Vec<Operand>) -> Exec {
    let [a, b] = <[Operand; 2]>::try_from(ops).ok().expect("two args");
    Box::new(move |ev, f| {
        let (va, vb) = (a.eval(ev, f)?, b.eval(ev, f)?);
        set_reg(&mut f.regs[r0], va);
        set_reg(&mut f.regs[r1], vb);
        Err(Signal::Recur(Vec::new()))
    })
}

fn recur3([r0, r1, r2]: [usize; 3], ops: Vec<Operand>) -> Exec {
    let [a, b, c] = <[Operand; 3]>::try_from(ops).ok().expect("three args");
    Box::new(move |ev, f| {
        let (va, vb, vc) = (a.eval(ev, f)?, b.eval(ev, f)?, c.eval(ev, f)?);
        set_reg(&mut f.regs[r0], va);
        set_reg(&mut f.regs[r1], vb);
        set_reg(&mut f.regs[r2], vc);
        Err(Signal::Recur(Vec::new()))
    })
}

fn recur4([r0, r1, r2, r3]: [usize; 4], ops: Vec<Operand>) -> Exec {
    let [a, b, c, d] = <[Operand; 4]>::try_from(ops).ok().expect("four args");
    Box::new(move |ev, f| {
        let (va, vb) = (a.eval(ev, f)?, b.eval(ev, f)?);
        let (vc, vd) = (c.eval(ev, f)?, d.eval(ev, f)?);
        set_reg(&mut f.regs[r0], va);
        set_reg(&mut f.regs[r1], vb);
        set_reg(&mut f.regs[r2], vc);
        set_reg(&mut f.regs[r3], vd);
        Err(Signal::Recur(Vec::new()))
    })
}

/// Any other `recur`: each value moves straight to its register
/// once every arg has evaluated (no buffer-to-iterator copy).
fn recur_n(targets: Arc<[usize]>, ops: Vec<Operand>) -> Exec {
    Box::new(move |ev, f| {
        let mut values: SmallVec<[Value; 8]> = SmallVec::new();
        for op in &ops {
            values.push(op.eval(ev, f)?);
        }
        for (r, v) in targets.iter().zip(values.iter_mut()) {
            set_reg(&mut f.regs[*r], std::mem::replace(v, Value::Nil));
        }
        Err(Signal::Recur(Vec::new()))
    })
}

/// An `and`/`or` step over the let-bound local `g`: `(let* [g a]
/// (if g b g))` answers `(a, b, true)`, `(let* [g a] (if g g b))`
/// `(a, b, false)`.
pub(crate) fn and_or_shape(expr: &Expr, g: usize) -> Option<(&Expr, &Expr, bool)> {
    let Expr::Let { bindings, body } = expr else {
        return None;
    };
    let ([(Pattern::Symbol(_), a)], [Expr::If { test, then, els }]) =
        (bindings.as_slice(), body.as_slice())
    else {
        return None;
    };
    let is_g = |e: &Expr| matches!(e, Expr::Local(i) if *i == g);
    match (is_g(test), is_g(then), is_g(els)) {
        (true, false, true) => Some((a, then, true)),
        (true, true, false) => Some((a, els, false)),
        _ => None,
    }
}

/// An `and`/`or` step at lexical slot `g` whose second arm `b` never reads `g`.
#[must_use]
pub fn and_or_test(expr: &Expr, g: usize) -> Option<(&Expr, &Expr, bool)> {
    let (a, b, is_and) = and_or_shape(expr, g)?;
    (!crate::vm_live::may_read(b, g, g + 1, g)).then_some((a, b, is_and))
}

/// One `loop` binding: the raw value's register, its init, and the
/// destructuring unpack (none for a symbol).
type LoopStep = (usize, Exec, Option<Exec>);

/// One `let` binding: a symbol's register and init, or a
/// destructuring step.
enum LetStep {
    Name(usize, Exec),
    Unpack(Exec),
}

/// A compiled `loop`.
struct LoopCode {
    steps: Vec<LoopStep>,
    targets: Arc<[usize]>,
    body: Exec,
    /// Whether any binding destructures (unpacks after each `recur`).
    unpacks: bool,
    /// The fused shape (single `if` body with a terminal `recur`
    /// in one branch), when detected.
    fused: Option<FusedLoop>,
    /// The flat shape (see [`FlatLoop`]) when the loop takes it:
    /// no destructuring loop bindings, no fused shape.
    flat: Option<FlatLoop>,
    /// The unboxed program (see [`crate::vm_scalar`]) tried first
    /// once compiled, when no unboxed-int fused program covers the
    /// loop.
    scalar: Option<LazyScalar>,
}

/// One flat-loop step: the `let`/`if`/`do` skeleton of a loop
/// body as a jump-threaded list, so an iteration pays one Rust
/// `match` dispatch per step instead of a dyn-closure call per
/// nesting level. Leaf forms stay compiled [`Exec`]s, evaluated
/// in exactly the order the closure tree evaluated them.
enum Step {
    /// Evaluate for effect, discard the value.
    Eval(Exec),
    /// A `let` name binding: evaluate into its register.
    Set(usize, Exec),
    /// A `let` destructuring step.
    Unpack(Exec),
    /// Jump to the target step when the test is falsy.
    JumpUnless(Test, usize),
    /// Jump to the target step.
    Jump(usize),
    /// A terminal `recur`: write the loop targets, restart.
    Recur(Box<[Operand]>),
    /// Evaluate and return from the loop.
    Exit(Exec),
}

/// A loop body as flat steps (see [`Step`]).
struct FlatLoop {
    steps: Box<[Step]>,
}

/// A fused loop body: test, recur operands (evaluated in order,
/// registers written after every operand), and the exit branch —
/// one Rust loop instead of a closure tree plus a signal per
/// iteration.
struct FusedLoop {
    test: Test,
    exit: Exec,
    ops: Vec<Operand>,
    recur_when_true: bool,
    /// The unboxed-int program for the same test/operands, when
    /// every piece mirrors on `i64` (see [`run_fused_int`]).
    int: Option<IntFused>,
}

/// An unboxed-int operand source.
#[derive(Clone, Copy)]
enum IntSrc {
    /// A loop variable, by position in the loop targets.
    State(usize),
    /// A loop-invariant register.
    Reg(usize),
    /// A captured local.
    Up(usize),
    /// An integer literal.
    Kst(i64),
}

/// One unboxed `recur` operand: a source, or a direct int op
/// over sources.
enum IntOperand {
    Src(IntSrc),
    One(crate::vm_ops::IntOp1, IntSrc),
    Two(crate::vm_ops::IntOp2, IntSrc, IntSrc),
}

/// An unboxed branch test over sources.
enum IntTest {
    One(crate::vm_ops::IntTest1, IntSrc),
    Two(crate::vm_ops::IntTest2, IntSrc, IntSrc),
}

/// A fused loop's unboxed-int program: while the loop state
/// stays `Int` and every site stays valid, iterations run on
/// `i64` locals with no `Value` traffic. The first miss
/// (non-`Int` state or source, an overflowing or otherwise
/// missing op, an invalid site, the exit test) writes the
/// state back boxed and hands the loop to [`run_fused`], so
/// every observable behavior comes from the ordinary road.
struct IntFused {
    test: IntTest,
    ops: Box<[IntOperand]>,
    sites: Box<[crate::vm_ops::Site]>,
}

/// Run a `loop`: bind in order (each init sees the earlier names),
/// then run the body, rewriting the raw registers (and unpacking
/// again) on every `recur`.
/// Write a tree-evaluated `recur`'s carried values into the loop
/// targets (the VM's own `recur` writes registers first and
/// carries none).
fn absorb_recur_values(code: &LoopCode, f: &mut Frame<'_>, values: Vec<Value>) {
    for (r, v) in code.targets.iter().zip(values) {
        f.regs[*r] = v;
    }
}

/// Re-unpack destructured loop bindings after a `recur` rewrote
/// their raw registers (no steps run for plain bindings).
fn run_unpacks(ev: &mut Evaluator, f: &mut Frame<'_>, code: &LoopCode) -> Result<(), Signal> {
    if code.unpacks {
        for unpack in code.steps.iter().filter_map(|(_, _, u)| u.as_ref()) {
            unpack(ev, f)?;
        }
    }
    Ok(())
}

fn run_loop(ev: &mut Evaluator, f: &mut Frame<'_>, code: &LoopCode) -> Result<Value, Signal> {
    for (r, init, unpack) in &code.steps {
        let v = init(ev, f)?;
        set_reg(&mut f.regs[*r], v);
        if let Some(unpack) = unpack {
            unpack(ev, f)?;
        }
    }
    run_loop_body(ev, f, code)
}

/// A loop's body after its binding steps ran (split from [`run_loop`]
/// so a fill-row fallback re-enters with its seed already placed).
fn run_loop_body(ev: &mut Evaluator, f: &mut Frame<'_>, code: &LoopCode) -> Result<Value, Signal> {
    if let Some(lazy) = &code.scalar {
        let prog = match lazy.prog.get() {
            Some(prog) => prog.as_deref(),
            None if ev.eager_tier => lazy.program(ev, &code.targets),
            None => return run_cold(ev, f, code, lazy),
        };
        if let Some(v) = crate::vm_scalar::try_run(ev, f, prog, &code.targets) {
            return Ok(v);
        }
    }
    // Unused by the roads that do not tick.
    let mut fuel = u32::MAX;
    run_boxed::<false>(ev, f, code, &mut fuel)
}

/// A two-init fallback (see `try_bfs_loop`) whose inits already
/// evaluated: place both, then run the body.
fn run_loop_seeded2(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    first: Value,
    second: Value,
) -> Result<Value, Signal> {
    set_reg(&mut f.regs[code.targets[0]], first);
    set_reg(&mut f.regs[code.targets[1]], second);
    run_loop_body(ev, f, code)
}

/// Run a loop whose scalar program is not compiled yet: boxed,
/// ticking toward [`HOT`] (see [`tick`]), and counting the entry
/// into the history (unless it handed over). The entry that gives
/// the history as many entries as the trip rule judges decides the
/// program now (most such loops never `recur` much: the rule turns
/// them down without a compile, and their entries stop counting).
#[inline(never)]
fn run_cold(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    lazy: &LazyScalar,
) -> Result<Value, Signal> {
    // At least one: concurrent entries may overshoot the heat.
    let start = HOT.saturating_sub(lazy.heat.load(Ordering::Relaxed)).max(1);
    let mut fuel = start;
    let out = run_boxed::<true>(ev, f, code, &mut fuel);
    // A hand-over refuels past `start` (the program counts that run).
    if fuel <= start {
        lazy.heat.fetch_add(start - fuel, Ordering::Relaxed);
        if lazy.entries.fetch_add(1, Ordering::Relaxed) + 1 >= crate::vm_scalar::JUDGE_AFTER {
            lazy.program(ev, &code.targets);
        }
    }
    out
}

/// A loop's boxed roads (after the bindings, the scalar program
/// declined or not yet compiled). While the program is not compiled
/// (`TICK`), the flat and fused ones tick `fuel` at each plain
/// `recur` (see [`tick`]); a loop that has neither destructures, and
/// has no scalar program.
fn run_boxed<const TICK: bool>(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    fuel: &mut u32,
) -> Result<Value, Signal> {
    if let Some(flat) = &code.flat {
        return run_flat::<TICK>(ev, f, code, flat, fuel);
    }
    if let Some(fused) = &code.fused {
        if let Some(int) = &fused.int {
            return run_fused_int(ev, f, code, fused, int);
        }
        return run_fused::<TICK>(ev, f, code, fused, fuel);
    }
    loop {
        match (code.body)(ev, f) {
            // The VM's own `recur` wrote the registers already.
            Err(Signal::Recur(values)) if values.is_empty() => {}
            // A tree-evaluated one carries the values.
            Err(Signal::Recur(values)) => absorb_recur_values(code, f, values),
            other => return other,
        }
        run_unpacks(ev, f, code)?;
    }
}

/// What a ticking road does at an iteration boundary (see [`tick`]).
enum Turn {
    /// Run the next iteration, still ticking.
    Go,
    /// The scalar program ran the loop out.
    Done(Value),
    /// Run the rest boxed without ticking (from where a miss of the
    /// program left the state).
    Cool,
}

/// A ticking road's iteration boundary (the loop state is all in the
/// target registers, as at entry): the one that spends the loop's
/// fuel compiles its scalar program and hands the rest of the loop
/// to it.
#[inline(always)]
fn tick(ev: &mut Evaluator, f: &mut Frame<'_>, code: &LoopCode, fuel: &mut u32) -> Turn {
    *fuel -= 1;
    if *fuel != 0 {
        return Turn::Go;
    }
    hand_over(ev, f, code, fuel).map_or(Turn::Cool, Turn::Done)
}

/// Compile the loop's program and run the rest of the loop on it
/// (`fuel` refills past any entry's, the sign of a hand-over).
#[cold]
#[inline(never)]
fn hand_over(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    fuel: &mut u32,
) -> Option<Value> {
    *fuel = u32::MAX;
    let prog = code.scalar.as_ref()?.program(ev, &code.targets);
    crate::vm_scalar::try_run(ev, f, prog, &code.targets)
}

/// A discarded evaluation's next step (see [`run_flat`]).
fn discard_value(v: Result<Value, Signal>, pc: usize) -> Result<usize, Signal> {
    v.map(|_| pc + 1)
}

/// A branch test's next step: fall through or jump.
fn branch_target(t: Result<bool, Signal>, pc: usize, target: usize) -> Result<usize, Signal> {
    t.map(|b| if b { pc + 1 } else { target })
}

/// A `recur` write's next step: back to the first.
fn restart(r: Result<(), Signal>) -> Result<usize, Signal> {
    r.map(|()| 0)
}

/// A flat `Set` step: evaluate into its register, next step on.
fn flat_set(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    r: usize,
    e: &Exec,
    pc: usize,
) -> Result<usize, Signal> {
    let v = e(ev, f)?;
    set_reg(&mut f.regs[r], v);
    Ok(pc + 1)
}

/// Run a flat loop body: step dispatch in one Rust loop (a
/// separate step function cost more than the closure call it
/// replaced). A `Recur` signal from an opaque leaf (a VM `recur`
/// inside a compiled subform, or a tree-evaluated one carrying
/// values) restarts at the first step, like [`run_loop`].
fn run_flat<const TICK: bool>(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    flat: &FlatLoop,
    fuel: &mut u32,
) -> Result<Value, Signal> {
    let mut pc = 0usize;
    loop {
        let flow = match &flat.steps[pc] {
            Step::Eval(e) | Step::Unpack(e) => discard_value(e(ev, f), pc),
            Step::Set(r, e) => flat_set(ev, f, *r, e, pc),
            Step::JumpUnless(test, target) => branch_target(test(ev, f), pc, *target),
            Step::Jump(target) => Ok(*target),
            Step::Recur(ops) => restart(write_recur_ops(ev, f, &code.targets, ops)),
            Step::Exit(e) => match e(ev, f) {
                Ok(v) => return Ok(v),
                Err(s) => Err(s),
            },
        };
        match flow {
            Ok(next) => pc = next,
            Err(Signal::Recur(values)) => {
                absorb_recur_values(code, f, values);
                pc = 0;
            }
            Err(s) => return Err(s),
        }
        // (The check stays out of the plain road: a ticking arm there
        // cost a dozen instructions per `recur`.)
        if TICK {
            if let Some(out) = flat_turn(ev, f, code, flat, pc, fuel) {
                return out;
            }
        }
    }
}

/// A ticking flat road after a step: at an iteration boundary (only
/// a restart lands on the first step; jumps go forward), see
/// [`tick`]. `Some` ends this road (the program ran the loop out, or
/// the rest of the loop runs on the plain road).
fn flat_turn(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    flat: &FlatLoop,
    pc: usize,
    fuel: &mut u32,
) -> Option<Result<Value, Signal>> {
    if pc != 0 {
        return None;
    }
    match tick(ev, f, code, fuel) {
        Turn::Go => None,
        Turn::Done(v) => Some(Ok(v)),
        Turn::Cool => Some(run_flat::<false>(ev, f, code, flat, fuel)),
    }
}

/// Point the not-yet-targeted jump step at `at` to the
/// current end of the step list.
fn patch_jump(steps: &mut [Step], at: usize) {
    let target = steps.len();
    if let Step::JumpUnless(_, t) | Step::Jump(t) = &mut steps[at] {
        *t = target;
    }
}

/// A literal `nil` form (its compile allocates nothing, so a
/// flat emitter may skip it without disturbing allocation).
fn is_nil_literal(e: &Expr) -> bool {
    matches!(e, Expr::Literal(Value::Nil))
}

/// The args of a bare terminal `recur` with the loop's arity.
fn terminal_recur(e: &Expr, arity: usize) -> Option<&Vec<Expr>> {
    match e {
        Expr::Recur(args) if args.len() == arity => Some(args),
        _ => None,
    }
}

fn fill_local(e: &Expr) -> Option<usize> {
    match e {
        Expr::Local(i) => Some(*i),
        _ => None,
    }
}

/// `(inc j)` / `(dec j)` over the loop counter.
fn fill_step_call<'e>(e: &'e Expr, name: &str, j: usize) -> Option<&'e DirectCall> {
    let c = core_call(e, name, 1)?;
    if fill_local(&c.args[0]) == Some(j) {
        Some(c)
    } else {
        None
    }
}

/// `(nth LOCAL key)`: the collection form, the key, and the call.
fn fill_nth_call(e: &Expr) -> Option<(&Expr, &Expr, &DirectCall)> {
    let c = core_call(e, "nth", 2)?;
    if matches!(c.args[0], Expr::Local(_)) {
        Some((&c.args[0], &c.args[1], c))
    } else {
        None
    }
}

/// `(let [g A] (if g g B))` (an `or`'s expansion, or the same shape
/// written out): the operands and `g`'s index.
fn fill_or_shape(e: &Expr) -> Option<(&Expr, &Expr, usize)> {
    let Expr::Let { bindings, body } = e else {
        return None;
    };
    let [(Pattern::Symbol(_), a)] = bindings.as_slice() else {
        return None;
    };
    let [b] = body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = b else {
        return None;
    };
    let g = fill_local(test)?;
    if fill_local(then)? != g {
        return None;
    }
    Some((a, els, g))
}

/// A best-index loop's matched parts (see `try_argmin_loop`):
/// `(loop [i i0 b b0] (if (>= i m) b ...))` keeping the index with
/// the smallest key. Positions index `[done, arrs, ...elem_vecs]`.
pub(crate) struct Argmin<'e> {
    pub(crate) i0: i64,
    pub(crate) b0: i64,
    pub(crate) m: &'e Expr,
    pub(crate) done: &'e Expr,
    pub(crate) arrs: &'e Expr,
    pub(crate) now: &'e Expr,
    pub(crate) elem_vecs: Vec<&'e Expr>,
    pub(crate) k: Vec<crate::vm_ops::ArgminElem>,
    pub(crate) b_elems: Vec<crate::vm_ops::ArgminElem>,
    sites: Vec<Arc<DirectCall>>,
}

/// A best-index loop's head: the inits, the bound, the skip test,
/// and the select branch.
struct ArgminHead<'e> {
    i0: i64,
    b0: i64,
    m: &'e Expr,
    skip: &'e Expr,
    select: &'e Expr,
    b: usize,
}

/// A best-index key element before positions resolve.
enum ArgminRaw<'e> {
    NthI(&'e Expr),
    NthB(&'e Expr),
    I,
    B,
    Lit(i64),
}

/// A best-index loop's head: `(loop [i i0 b b0] (if (>= i m) b
/// (if skip (recur (inc i) b) select)))`.
fn argmin_head<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    i: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<ArgminHead<'e>> {
    let b = i + 1;
    let [(ipat, i_init), (bpat, b_init)] = bindings else {
        return None;
    };
    if !matches!(ipat, Pattern::Symbol(_)) || !matches!(bpat, Pattern::Symbol(_)) {
        return None;
    }
    let (Expr::Literal(Value::Int(i0)), Expr::Literal(Value::Int(b0))) = (i_init, b_init) else {
        return None;
    };
    if *i0 < 0 {
        return None;
    }
    let [only] = body else {
        return None;
    };
    let Expr::If { test, then, els } = only else {
        return None;
    };
    let gt = core_call(test, ">=", 2)?;
    sites.push(site_of(gt));
    let [ii, m] = call_args::<2>(gt)?;
    if fill_local(ii)? != i || !matches!(m, Expr::Local(_) | Expr::Literal(_)) {
        return None;
    }
    if fill_local(then)? != b {
        return None;
    }
    let Expr::If {
        test: skip,
        then: kept,
        els: select,
    } = els.as_ref()
    else {
        return None;
    };
    let [inc_i, bb] = recur_args::<2>(kept)?;
    let inc = fill_step_call(inc_i, "inc", i)?;
    sites.push(site_of(inc));
    if fill_local(bb)? != b {
        return None;
    }
    Some(ArgminHead {
        i0: *i0,
        b0: *b0,
        m,
        skip,
        select,
        b,
    })
}

/// A best-index skip: `(or (nth done i) (> (nth arrs i) now))`.
/// The `or` temp reads from the AST (sibling lets reuse dead
/// indices, so temps are never predicted).
fn argmin_skip<'e>(
    skip: &'e Expr,
    i: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<(&'e Expr, &'e Expr, &'e Expr, usize)> {
    let (a, b, gg) = fill_or_shape(skip)?;
    (gg != i && gg != i + 1).then_some(())?;
    let (done, a_key, nth_done) = fill_nth_call(a)?;
    sites.push(site_of(nth_done));
    if fill_local(a_key)? != i || !matches!(done, Expr::Local(_)) {
        return None;
    }
    let gt = core_call(b, ">", 2)?;
    sites.push(site_of(gt));
    let [x, now] = call_args::<2>(gt)?;
    let (arrs, x_key, nth_arrs) = fill_nth_call(x)?;
    sites.push(site_of(nth_arrs));
    if fill_local(x_key)? != i || !matches!(arrs, Expr::Local(_)) || !matches!(now, Expr::Local(_))
    {
        return None;
    }
    Some((done, arrs, now, gg))
}

/// A best-index key element: `(nth v i|b)`, `i`, `b`, or an `Int`.
fn argmin_elem<'e>(e: &'e Expr, i: usize, b: usize) -> Option<ArgminRaw<'e>> {
    if let Some(idx) = fill_local(e) {
        if idx == i {
            return Some(ArgminRaw::I);
        }
        if idx == b {
            return Some(ArgminRaw::B);
        }
        return None;
    }
    if let Expr::Literal(Value::Int(n)) = e {
        return Some(ArgminRaw::Lit(*n));
    }
    let (v, key, _) = fill_nth_call(e)?;
    match fill_local(key)? {
        kk if kk == i => Some(ArgminRaw::NthI(v)),
        kk if kk == b => Some(ArgminRaw::NthB(v)),
        _ => None,
    }
}

/// A best-index select's recurs: `(recur (inc i) i)` then
/// `(recur (inc i) b)`.
fn argmin_recurs(
    take_i: &Expr,
    keep_b: &Expr,
    i: usize,
    b: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<()> {
    let [inc1, ii] = recur_args::<2>(take_i)?;
    let inc = fill_step_call(inc1, "inc", i)?;
    sites.push(site_of(inc));
    if fill_local(ii)? != i {
        return None;
    }
    let [inc2, bb] = recur_args::<2>(keep_b)?;
    let inc = fill_step_call(inc2, "inc", i)?;
    sites.push(site_of(inc));
    if fill_local(bb)? != b {
        return None;
    }
    Some(())
}

/// A best-index better: `(or (neg? b) (neg? (compare k vecb)))` in
/// either argument order. Returns the other key's elements with a
/// swap flag (compare-argument order). The `k` read must be deeper
/// than the loop vars but not the live `or` temp (a dead temp's
/// reused slot is `k` by scoping).
/// A best-index `k` slot: the skip temp's reused slot or a
/// deeper let slot — never a loop var, the live `or` temp, or an
/// outer local.
fn argmin_is_k(kk: usize, i: usize, b: usize, gg: usize, g_skip: usize) -> bool {
    kk == g_skip || (kk != i && kk != b && kk != gg && kk > i + 1)
}

fn argmin_better<'e>(
    better: &'e Expr,
    i: usize,
    b: usize,
    g_skip: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<(&'e Expr, bool)> {
    let (neg_b, neg_cmp, gg) = fill_or_shape(better)?;
    (gg != i && gg != b).then_some(())?;
    let neg1 = core_call(neg_b, "neg?", 1)?;
    sites.push(site_of(neg1));
    if fill_local(&neg1.args[0])? != b {
        return None;
    }
    let neg2 = core_call(neg_cmp, "neg?", 1)?;
    sites.push(site_of(neg2));
    let cmp = core_call(&neg2.args[0], "compare", 2)?;
    sites.push(site_of(cmp));
    let [x, y] = call_args::<2>(cmp)?;
    // The `k` read is the let's (see `argmin_is_k`).
    let kx = fill_local(x).filter(|kk| argmin_is_k(*kk, i, b, gg, g_skip));
    let ky = fill_local(y).filter(|kk| argmin_is_k(*kk, i, b, gg, g_skip));
    if kx.is_some() == ky.is_some() {
        return None;
    }
    if kx.is_some() {
        Some((y, false))
    } else {
        Some((x, true))
    }
}

/// Best-index raw keys in compare-argument order: `k`'s elements
/// never read `b` (the key evaluates before the short-circuit).
fn argmin_keys<'e>(
    k_elems: &'e [Expr],
    b_elems: &'e [Expr],
    i: usize,
    b: usize,
    swapped: bool,
) -> Option<(Vec<ArgminRaw<'e>>, Vec<ArgminRaw<'e>>)> {
    if k_elems.len() != b_elems.len() {
        return None;
    }
    let mut k_raw = Vec::with_capacity(k_elems.len());
    for e in k_elems {
        match argmin_elem(e, i, b)? {
            raw @ (ArgminRaw::NthI(_) | ArgminRaw::I | ArgminRaw::Lit(_)) => k_raw.push(raw),
            _ => return None,
        }
    }
    let mut b_raw = Vec::with_capacity(b_elems.len());
    for e in b_elems {
        b_raw.push(argmin_elem(e, i, b)?);
    }
    if swapped {
        Some((b_raw, k_raw))
    } else {
        Some((k_raw, b_raw))
    }
}

/// A best-index select: `(let [k veck] (if better ...))`. Returns
/// the raw keys in compare-argument order.
fn argmin_select_shape<'e>(
    select: &'e Expr,
    i: usize,
    b: usize,
    g_skip: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<(Vec<ArgminRaw<'e>>, Vec<ArgminRaw<'e>>)> {
    let Expr::Let {
        bindings: lets,
        body: lbody,
    } = select
    else {
        return None;
    };
    let [(Pattern::Symbol(_), veck)] = lets.as_slice() else {
        return None;
    };
    let [branch] = lbody.as_slice() else {
        return None;
    };
    let Expr::If {
        test: better,
        then: take_i,
        els: keep_b,
    } = branch
    else {
        return None;
    };
    argmin_recurs(take_i, keep_b, i, b, sites)?;
    let (vecb, swapped) = argmin_better(better, i, b, g_skip, sites)?;
    let Expr::VecLit(k_elems, None) = veck else {
        return None;
    };
    let Expr::VecLit(b_elems, None) = vecb else {
        return None;
    };
    argmin_keys(k_elems, b_elems, i, b, swapped)
}

/// Resolve best-index raw keys to positions over `[done, arrs,
/// ...elem_vecs]`: `arrs` reuses position 1, anything else takes a
/// fresh one (position 0 stays the unscanned skip flags).
fn argmin_resolve(
    raw: &[ArgminRaw<'_>],
    elem_vecs: &mut Vec<usize>,
    arrs_idx: usize,
) -> Vec<crate::vm_ops::ArgminElem> {
    use crate::vm_ops::ArgminElem;
    raw.iter()
        .map(|e| match e {
            ArgminRaw::NthI(v) => {
                let idx = fill_local(v).expect("an argmin key vector is a local");
                ArgminElem::NthI(argmin_pos(elem_vecs, arrs_idx, idx))
            }
            ArgminRaw::NthB(v) => {
                let idx = fill_local(v).expect("an argmin key vector is a local");
                ArgminElem::NthB(argmin_pos(elem_vecs, arrs_idx, idx))
            }
            ArgminRaw::I => ArgminElem::I,
            ArgminRaw::B => ArgminElem::B,
            ArgminRaw::Lit(n) => ArgminElem::Lit(*n),
        })
        .collect()
}

/// A key vector's position: `arrs` reuses position 1, anything else
/// takes a fresh one past `[done, arrs]`.
fn argmin_pos(elem_vecs: &mut Vec<usize>, arrs_idx: usize, idx: usize) -> usize {
    if idx == arrs_idx {
        return 1;
    }
    if let Some(p) = elem_vecs.iter().position(|v| *v == idx) {
        return p + 2;
    }
    elem_vecs.push(idx);
    elem_vecs.len() + 1
}

/// One `(subvec v 0 n)` side: the vector, the bound, and the call.
fn some_prefix_side(e: &Expr) -> Option<(&Expr, &Expr, &DirectCall)> {
    let sub = core_call(e, "subvec", 3)?;
    let [v, start, n] = call_args::<3>(sub)?;
    if !matches!(start, Expr::Literal(Value::Int(0))) {
        return None;
    }
    if !matches!(v, Expr::Local(_)) || !matches!(n, Expr::Local(_) | Expr::Literal(_)) {
        return None;
    }
    Some((v, n, sub))
}

#[cfg(test)]
thread_local! {
    /// Tests: compile without the program-specific kernels, for
    /// the reference answers the kernel tests compare against.
    pub(crate) static NO_KERNELS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the program-specific kernels (n-queens, kd-tree,
/// partition tree, Baum-Welch, preorder build, memo, table probes,
/// best index, BFS, level order, matrix row, RED gateway, prefix
/// search) may compile: always, outside tests.
#[inline]
fn kernels_on() -> bool {
    #[cfg(test)]
    {
        !NO_KERNELS.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// A some-prefix search's matched parts (see `try_some_prefix`):
/// the predicate and collection, the destructure's part count and
/// compared part, the outer row and the two bounds, and the core
/// sites (`some`, `=`, both `subvec`s).
pub(crate) struct SomePrefix<'e> {
    pub(crate) pred: &'e Expr,
    pub(crate) coll: &'e Expr,
    pub(crate) parts: usize,
    pub(crate) part: usize,
    pub(crate) v2: &'e Expr,
    pub(crate) n1: &'e Expr,
    pub(crate) n2: &'e Expr,
    sites: [&'e DirectCall; 4],
}

/// Match `(some (fn [[a …]] (= (subvec a 0 n1) (subvec v2 0 n2)))
/// coll)` at visible count `base` (either `=` side may hold the
/// part).
pub(crate) fn some_prefix_shape(call: &DirectCall, base: usize) -> Option<SomePrefix<'_>> {
    let ([pred, coll], Some("some")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
    else {
        return None;
    };
    let (body, parts) = anon_vec_body(pred)?;
    let ([eq], true) = (body, parts > 0) else {
        return None;
    };
    let (part, v2, n1, n2, eq_call, sub1, sub2) = some_prefix_eq(eq, base, parts)?;
    Some(SomePrefix {
        pred,
        coll,
        parts,
        part,
        v2,
        n1,
        n2,
        sites: [call, eq_call, sub1, sub2],
    })
}

/// A some-prefix search's compiled operands (see `try_some_prefix`).
struct SomePrefixOps {
    pred: Operand,
    input: Operand,
    v2: Operand,
    n1: Operand,
    n2: Operand,
    site: Arc<DirectCall>,
    span: Span,
    parts: usize,
    part: usize,
}

/// Run one some-prefix search: equal non-negative int bounds walk
/// natively (a hit is `true`, a miss `nil`); anything else runs the
/// ordinary `some` over the evaluated collection.
fn some_prefix_exec(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    ops: &SomePrefixOps,
) -> Result<Value, Signal> {
    let cur = ops.input.eval(ev, f)?;
    let v2 = ops.v2.eval(ev, f)?;
    let n = match (ops.n1.eval(ev, f)?, ops.n2.eval(ev, f)?) {
        (Value::Int(n1), Value::Int(n2)) if n1 == n2 => usize::try_from(n1).ok(),
        _ => None,
    };
    let pre = std::slice::from_ref(&ops.pred);
    let Some(n) = n else {
        return call_seeded(ev, f, &ops.site, pre, [cur]);
    };
    let (parts, part) = (ops.parts, ops.part);
    let out = ev.with_native_span(ops.span, |ev| {
        crate::coll::some_prefix_search(ev, cur.clone(), parts, part, &v2, n)
            .map_err(|e| ev.throw(e))
    })?;
    match out {
        crate::coll::PrefixOut::Hit => Ok(Value::Bool(true)),
        crate::coll::PrefixOut::Miss => Ok(Value::Nil),
        crate::coll::PrefixOut::Decline => call_seeded(ev, f, &ops.site, pre, [cur]),
    }
}

/// A some-prefix part position: a param part local, else `None`.
fn some_prefix_part(e: &Expr, base: usize, parts: usize) -> Option<usize> {
    match e {
        Expr::Local(idx) if *idx >= base && *idx < base + parts => Some(idx - base),
        _ => None,
    }
}

/// A some-prefix `=`: two `(subvec v 0 n)` sides, one over a param
/// part and one over an outer local, with bounds outside the
/// params. Returns the part position, the outer form, the bounds
/// (compared side first), and the calls.
fn some_prefix_eq(
    eq: &Expr,
    base: usize,
    parts: usize,
) -> Option<(
    usize,
    &Expr,
    &Expr,
    &Expr,
    &DirectCall,
    &DirectCall,
    &DirectCall,
)> {
    let eq_call = core_call(eq, "=", 2)?;
    let [x, y] = call_args::<2>(eq_call)?;
    let (vx, nx, subx) = some_prefix_side(x)?;
    let (vy, ny, suby) = some_prefix_side(y)?;
    let (p, v2, n1, n2) = match (
        some_prefix_part(vx, base, parts),
        some_prefix_part(vy, base, parts),
    ) {
        (Some(p), None) => (p, vy, nx, ny),
        (None, Some(p)) => (p, vx, ny, nx),
        _ => return None,
    };
    // The outer form and the bounds run once, outside the fn.
    [v2, n1, n2]
        .iter()
        .all(|x| reads_below(x, base))
        .then_some((p, v2, n1, n2, eq_call, subx, suby))
}

/// Best-index hoisted reads: outer locals (below the loop
/// counter), so they stay fixed for the scan. Returns the
/// done/arrs/now slots.
fn argmin_hoisted(
    done: &Expr,
    arrs: &Expr,
    now: &Expr,
    m: &Expr,
    i: usize,
) -> Option<(usize, usize, usize)> {
    let done_idx = fill_local(done)?;
    let arrs_idx = fill_local(arrs)?;
    let now_idx = fill_local(now)?;
    if done_idx >= i || arrs_idx >= i || now_idx >= i {
        return None;
    }
    reads_below(m, i).then_some((done_idx, arrs_idx, now_idx))
}

/// Best-index element vectors over outer locals (below the loop
/// counter), so they stay fixed for the scan.
fn argmin_vecs_outer(k_raw: &[ArgminRaw], b_raw: &[ArgminRaw], i: usize) -> Option<()> {
    for e in k_raw.iter().chain(b_raw.iter()) {
        match e {
            ArgminRaw::NthI(v) | ArgminRaw::NthB(v) => {
                let idx = fill_local(v)?;
                if idx >= i {
                    return None;
                }
            }
            _ => {}
        }
    }
    Some(())
}

/// A best-index loop (see `try_argmin_loop`), with the loop counter
/// at lexical index `i`. Every direct call in the shape joins
/// `sites`, so a rebound core op falls back.
pub(crate) fn argmin_shape<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    i: usize,
) -> Option<Argmin<'e>> {
    inits_below(bindings, i)?;
    let mut sites: Vec<Arc<DirectCall>> = Vec::new();
    let head = argmin_head(bindings, body, i, &mut sites)?;
    let (done, arrs, now, g_skip) = argmin_skip(head.skip, i, &mut sites)?;
    let (k_raw, b_raw) = argmin_select_shape(head.select, i, head.b, g_skip, &mut sites)?;
    let (_done_idx, arrs_idx, _now_idx) = argmin_hoisted(done, arrs, now, head.m, i)?;
    argmin_vecs_outer(&k_raw, &b_raw, i)?;
    let mut vecs: Vec<usize> = Vec::new();
    let kk = argmin_resolve(&k_raw, &mut vecs, arrs_idx);
    let bb = argmin_resolve(&b_raw, &mut vecs, arrs_idx);
    let mut elem_vecs: Vec<&'e Expr> = Vec::with_capacity(vecs.len());
    for idx in &vecs {
        elem_vecs.push(argmin_vec_expr(&k_raw, &b_raw, *idx)?);
    }
    Some(Argmin {
        i0: head.i0,
        b0: head.b0,
        m: head.m,
        done,
        arrs,
        now,
        elem_vecs,
        k: kk,
        b_elems: bb,
        sites,
    })
}

/// An element vector's form by lexical index (it matched one).
fn argmin_vec_expr<'e>(
    k_raw: &[ArgminRaw<'e>],
    b_raw: &[ArgminRaw<'e>],
    idx: usize,
) -> Option<&'e Expr> {
    k_raw.iter().chain(b_raw.iter()).find_map(|e| match e {
        ArgminRaw::NthI(v) | ArgminRaw::NthB(v) if fill_local(v) == Some(idx) => Some(*v),
        _ => None,
    })
}

/// A BFS loop's matched parts (see `try_bfs_loop`): a queue and
/// distance vector threaded through neighbor reduces.
pub(crate) struct Bfs<'e> {
    pub(crate) q_init: &'e Expr,
    pub(crate) d_init: &'e Expr,
    pub(crate) adj: &'e Expr,
    sites: Vec<Arc<DirectCall>>,
}

/// A BFS loop's head: the inits and the reduce.
struct BfsHead<'e> {
    q_init: &'e Expr,
    d_init: &'e Expr,
    red: &'e Expr,
    q: usize,
    d: usize,
    u: usize,
}

/// A plain vector pattern of `n` symbol elements (no rest, no
/// as): the destructured loop/reduce params.
fn pat_vec_syms(vp: &VecPattern, n: usize) -> Option<()> {
    if vp.rest.is_some() || vp.as_sym.is_some() || vp.fixed.len() != n {
        return None;
    }
    if !vp.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    Some(())
}

/// A BFS loop's head: `(loop [q qi d di] (if (empty? q) d
/// (let [u (peek q)] step)))`.
fn bfs_head<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    q: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<BfsHead<'e>> {
    let d = q + 1;
    let u = q + 2;
    let [(qpat, q_init), (dpat, d_init)] = bindings else {
        return None;
    };
    if !matches!(qpat, Pattern::Symbol(_)) || !matches!(dpat, Pattern::Symbol(_)) {
        return None;
    }
    let [only] = body else {
        return None;
    };
    let Expr::If { test, then, els } = only else {
        return None;
    };
    let empty = core_call(test, "empty?", 1).filter(|c| fill_local(&c.args[0]) == Some(q))?;
    sites.push(site_of(empty));
    if fill_local(then)? != d {
        return None;
    }
    let Expr::Let {
        bindings: lets,
        body: lbody,
    } = els.as_ref()
    else {
        return None;
    };
    // The analyzer merges the nested lets: `[u (peek q)]` and
    // `[[q2 d2] (reduce ...)]` arrive as one two-binding `let`.
    let [(Pattern::Symbol(_), u_init), (Pattern::Vec(vp), red)] = lets.as_slice() else {
        return None;
    };
    pat_vec_syms(vp, 2)?;
    let [rec] = lbody.as_slice() else {
        return None;
    };
    let Expr::Recur(args) = rec else {
        return None;
    };
    // Two args: the analyzer pins `recur` to the loop's two bindings.
    let (a, b) = (&args[0], &args[1]);
    let (Expr::Local(a), Expr::Local(b)) = (a, b) else {
        return None;
    };
    if *a == *b || [*a, *b].iter().any(|x| *x < u + 1) {
        return None;
    }
    let peek = core_call(u_init, "peek", 1)?;
    sites.push(site_of(peek));
    if fill_local(&peek.args[0])? != q {
        return None;
    }
    Some(BfsHead {
        q_init,
        d_init,
        red,
        q,
        d,
        u,
    })
}

/// A BFS reduce's adjacency: `(reduce rfn [(pop q) d] (nth adj u))`
/// returns `adj`.
fn step_adj<'e>(
    red: &'e Expr,
    q: usize,
    d: usize,
    u: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<&'e Expr> {
    let call = core_call(red, "reduce", 3)?;
    sites.push(site_of(call));
    // Three args: `core_call` pinned the arity.
    let (rfn, init, coll) = (&call.args[0], &call.args[1], &call.args[2]);
    let Expr::VecLit(inits, None) = init else {
        return None;
    };
    let [pop_q, dd] = inits.as_slice() else {
        return None;
    };
    let pop = core_call(pop_q, "pop", 1)?;
    sites.push(site_of(pop));
    if fill_local(&pop.args[0])? != q || fill_local(dd)? != d {
        return None;
    }
    let (adj, adj_key, nth_adj) = fill_nth_call(coll)?;
    sites.push(site_of(nth_adj));
    if fill_local(adj_key)? != u || !matches!(adj, Expr::Local(_)) {
        return None;
    }
    bfs_rfn(rfn, u, sites)?;
    Some(adj)
}

/// A BFS neighbor test: `(neg? (nth d w))`.
fn bfs_rfn_test(test: &Expr, rd: usize, rw: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<()> {
    let neg = core_call(test, "neg?", 1)?;
    sites.push(site_of(neg));
    let (dd, dw, nth_dw) = fill_nth_call(&neg.args[0])?;
    sites.push(site_of(nth_dw));
    if fill_local(dd)? != rd || fill_local(dw)? != rw {
        return None;
    }
    Some(())
}

/// A BFS neighbor take: `[(conj q w) (assoc d w (inc (nth d u)))]`.
/// A BFS take-arm queue step: `(conj q w)` over the queue and
/// neighbor params.
fn bfs_take_conj(
    conj_qw: &Expr,
    rq: usize,
    rw: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<()> {
    let conj = core_call(conj_qw, "conj", 2)?;
    sites.push(site_of(conj));
    // Two args: `core_call` pinned the arity.
    let (qq, ww) = (&conj.args[0], &conj.args[1]);
    if fill_local(qq)? != rq || fill_local(ww)? != rw {
        return None;
    }
    Some(())
}

/// A BFS take-arm distance step: `(assoc d w step)` over the
/// distance and neighbor params, returning the step.
fn bfs_take_assoc<'e>(
    assoc_dw: &'e Expr,
    rd: usize,
    rw: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<&'e Expr> {
    let assoc = core_call(assoc_dw, "assoc", 3)?;
    sites.push(site_of(assoc));
    // Three args: `core_call` pinned the arity.
    let (ddd, www, inc_du) = (&assoc.args[0], &assoc.args[1], &assoc.args[2]);
    if fill_local(ddd)? != rd || fill_local(www)? != rw {
        return None;
    }
    Some(inc_du)
}

/// A BFS take-arm step: `(inc (nth d u))` over the distances and
/// the current node.
fn bfs_take_inc(
    inc_du: &Expr,
    rd: usize,
    u: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<()> {
    let inc = core_call(inc_du, "inc", 1)?;
    sites.push(site_of(inc));
    let (dddd, du, nth_du) = fill_nth_call(&inc.args[0])?;
    sites.push(site_of(nth_du));
    if fill_local(dddd)? != rd || fill_local(du)? != u {
        return None;
    }
    Some(())
}

fn bfs_rfn_take(
    then: &Expr,
    rq: usize,
    rd: usize,
    rw: usize,
    u: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<()> {
    let Expr::VecLit(take, None) = then else {
        return None;
    };
    let [conj_qw, assoc_dw] = take.as_slice() else {
        return None;
    };
    bfs_take_conj(conj_qw, rq, rw, sites)?;
    let inc_du = bfs_take_assoc(assoc_dw, rd, rw, sites)?;
    bfs_take_inc(inc_du, rd, u, sites)
}

/// A BFS neighbor fn: `(fn [[q d] w] (if (neg? (nth d w))
/// [(conj q w) (assoc d w (inc (nth d u)))] [q d]))` with params
/// right past `u` (no closed lets between, so no reuse).
fn bfs_rfn(rfn: &Expr, u: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<()> {
    let Expr::Fn(fun) = rfn else {
        return None;
    };
    // Anonymous only: named fns analyze to `LetFn`, so the display
    // arm never fires alone — it rides the arity check's line.
    let anon = fun.display.contains("/fn--");
    if !anon || fun.arities.len() != 1 {
        return None;
    }
    let arity = &fun.arities[0];
    if arity.rest.is_some() {
        return None;
    }
    let [acc_pat, w_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let Pattern::Vec(vp) = acc_pat else {
        return None;
    };
    pat_vec_syms(vp, 2)?;
    if !matches!(w_pat, Pattern::Symbol(_)) {
        return None;
    }
    let rq = u + 1;
    let rd = u + 2;
    let rw = u + 3;
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = body else {
        return None;
    };
    bfs_rfn_test(test, rd, rw, sites)?;
    bfs_rfn_take(then, rq, rd, rw, u, sites)?;
    let Expr::VecLit(keep, None) = els.as_ref() else {
        return None;
    };
    let [kq, kd] = keep.as_slice() else {
        return None;
    };
    if fill_local(kq)? != rq || fill_local(kd)? != rd {
        return None;
    }
    Some(())
}

/// A matrix-row loop's matched parts (see `try_matrix_row`).
pub(crate) struct MatRow<'e> {
    pub(crate) j_init: &'e Expr,
    pub(crate) seed: &'e Expr,
    pub(crate) m: &'e Expr,
    pub(crate) i: &'e Expr,
    pub(crate) k: &'e Expr,
    pub(crate) f: &'e Expr,
    pub(crate) r1: &'e Expr,
    pub(crate) r2: &'e Expr,
    pub(crate) op: crate::vm_ops::MatOp,
    pub(crate) op2: crate::vm_ops::MatOp,
    pub(crate) a_first: bool,
    pub(crate) f_first: bool,
    sites: Vec<Arc<DirectCall>>,
}

/// A matrix-row loop's compiled operands (see `try_matrix_row`):
/// the inits plus the optional source rows (`None` reads the
/// seed row itself).
struct MatRowOps {
    j0: Operand,
    seed: Operand,
    m: Operand,
    i: Operand,
    k: Operand,
    f: Operand,
    r1: Option<Operand>,
    r2: Option<Operand>,
}

/// Evaluate `try_matrix_row` operands: `(j0, seed, m, i, k, f,
/// r1, r2)`.
#[allow(clippy::type_complexity)]
fn mat_row_eval(
    ops: &MatRowOps,
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
) -> Result<
    (
        Value,
        Value,
        Value,
        Value,
        Value,
        Value,
        Option<Value>,
        Option<Value>,
    ),
    Signal,
> {
    let j0 = ops.j0.eval(ev, f)?;
    let seed = ops.seed.eval(ev, f)?;
    let m = ops.m.eval(ev, f)?;
    let i = ops.i.eval(ev, f)?;
    let k = ops.k.eval(ev, f)?;
    let fv = ops.f.eval(ev, f)?;
    let r1v = ops.r1.as_ref().map(|op| op.eval(ev, f)).transpose()?;
    let r2v = ops.r2.as_ref().map(|op| op.eval(ev, f)).transpose()?;
    Ok((j0, seed, m, i, k, fv, r1v, r2v))
}

/// Unpack evaluated `try_matrix_row` bounds: `(j0, seed, m,
/// row_i, row_k, factor)`. `Err` carries the seeded fallback's
/// `(j0, seed)`.
#[allow(clippy::type_complexity)]
fn mat_row_unpack(
    j0: Value,
    seed: Value,
    m: Value,
    i: Value,
    k: Value,
    fv: Value,
) -> Result<(i64, Value, i64, i64, i64, f64), (Value, Value)> {
    // One check: `j0` reads a literal or `inc` (an `Int` or a
    // throw from the operand itself), so only `m`/`i`/`k` can
    // decline here — with the same seeded payload either way.
    let (Value::Int(j0i), Value::Int(m), Value::Int(row_i), Value::Int(row_k)) = (&j0, &m, &i, &k)
    else {
        return Err((j0, seed));
    };
    let (j0i, m, row_i, row_k) = (*j0i, *m, *row_i, *row_k);
    let factor = match fv {
        Value::Double(x) => x,
        Value::Int(x) => x as f64,
        _ => return Err((Value::Int(j0i), seed)),
    };
    Ok((j0i, seed, m, row_i, row_k, factor))
}

/// Run one `try_matrix_row` step: the kernel over the unpacked
/// bounds, else the seeded ordinary loop.
#[allow(clippy::too_many_arguments)]
fn mat_row_run(
    ops: &MatRowOps,
    op: crate::vm_ops::MatOp,
    op2: crate::vm_ops::MatOp,
    a_first: bool,
    f_first: bool,
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    fallback: &LoopCode,
) -> Result<Value, Signal> {
    let (j0, seed, m, i, k, fv, r1v, r2v) = mat_row_eval(ops, ev, f)?;
    let flags = (op, op2, a_first, f_first);
    match mat_row_native([j0, seed, m, i, k, fv], r1v.as_ref(), r2v.as_ref(), flags) {
        Ok(v) => Ok(v),
        Err((j0, seed)) => run_loop_seeded2(ev, f, fallback, j0, seed),
    }
}

/// One matrix-row recompute over evaluated `[j0 seed m i k f]`
/// (see [`mat_row_run`]): the new matrix, or the `(j0, seed)` to
/// seed the ordinary loop with.
pub(crate) fn mat_row_native(
    [j0, seed, m, i, k, fv]: [Value; 6],
    r1: Option<&Value>,
    r2: Option<&Value>,
    (op, op2, a_first, f_first): (crate::vm_ops::MatOp, crate::vm_ops::MatOp, bool, bool),
) -> Result<Value, (Value, Value)> {
    let (j0, seed, m, row_i, row_k, factor) = mat_row_unpack(j0, seed, m, i, k, fv)?;
    let inp = crate::vm_ops::MatRowIn {
        seed: &seed,
        r1,
        r2,
        m,
        j0,
        row_i,
        row_k,
        f: factor,
        op,
        op2,
        a_first,
        f_first,
    };
    let out = crate::vm_ops::matrix_row_update(&inp);
    out.ok_or((Value::Int(j0), seed))
}

/// A `(nth (nth r x) y)`: the matrix, the row, the column, and the
/// calls (inner first).
fn mat_nth2(e: &Expr) -> Option<(&Expr, &Expr, &Expr, &DirectCall, &DirectCall)> {
    let outer = core_call(e, "nth", 2)?;
    // `core_call` pinned two args.
    let (mid, col) = (&outer.args[0], &outer.args[1]);
    let (mat, row, inner) = fill_nth_call(mid)?;
    Some((mat, row, col, inner, outer))
}

/// A matrix-row value's matched parts.
struct MatVal<'e> {
    op: crate::vm_ops::MatOp,
    op2: crate::vm_ops::MatOp,
    a_first: bool,
    f_first: bool,
    r1: &'e Expr,
    i_side: &'e Expr,
    r2: &'e Expr,
    k_side: &'e Expr,
    f_side: &'e Expr,
    calls: [&'e DirectCall; 6],
}

/// An arithmetic core op by name.
fn mat_op(name: &str) -> Option<crate::vm_ops::MatOp> {
    match name {
        "+" => Some(crate::vm_ops::MatOp::Add),
        "-" => Some(crate::vm_ops::MatOp::Sub),
        "*" => Some(crate::vm_ops::MatOp::Mul),
        "/" => Some(crate::vm_ops::MatOp::Div),
        _ => None,
    }
}

/// A matrix-row value's outer op: `(op a (op2 ...))` in either
/// order. Returns the op, the `a` side, and the inner call.
fn mat_val_outer(
    val: &Expr,
) -> Option<(crate::vm_ops::MatOp, bool, &Expr, &DirectCall, &DirectCall)> {
    let Expr::DirectNative(op_call) = val else {
        return None;
    };
    let op = mat_op(crate::vm_ops::core_name(op_call)?)?;
    let [x, y] = op_call.args.as_slice() else {
        return None;
    };
    let a_first = mat_nth2(x).is_some();
    let inner = if a_first { y } else { x };
    let Expr::DirectNative(op2_call) = inner else {
        return None;
    };
    Some((op, a_first, if a_first { x } else { y }, op_call, op2_call))
}

/// A matrix-row value (see [`mat_val_outer`]): the inner op's
/// operands resolve to a double-`nth` over the counter and a local
/// or literal factor.
/// One `mat_val` index side: the index at `j` over a local row.
fn mat_val_side(r: &Expr, idx: &Expr, j: usize) -> Option<()> {
    if fill_local(idx)? != j || !matches!(r, Expr::Local(_)) {
        return None;
    }
    Some(())
}

fn mat_val(val: &Expr, j: usize) -> Option<MatVal<'_>> {
    let (op, a_first, a_side, op_call, op2_call) = mat_val_outer(val)?;
    let op2 = mat_op(crate::vm_ops::core_name(op2_call)?)?;
    let [p, q] = op2_call.args.as_slice() else {
        return None;
    };
    let (r1, i_side, aj, in1, out1) = mat_nth2(a_side)?;
    mat_val_side(r1, aj, j)?;
    let f_first = mat_nth2(q).is_some();
    let (b_side, f_side) = if f_first { (q, p) } else { (p, q) };
    let (r2, k_side, bj, in2, out2) = mat_nth2(b_side)?;
    mat_val_side(r2, bj, j)?;
    if !matches!(f_side, Expr::Local(_) | Expr::Literal(_)) {
        return None;
    }
    if fill_local(r1) == Some(j) || fill_local(r2) == Some(j) {
        return None;
    }
    Some(MatVal {
        op,
        op2,
        a_first,
        f_first,
        r1,
        i_side,
        r2,
        k_side,
        f_side,
        calls: [op_call, op2_call, in1, out1, in2, out2],
    })
}

/// A matrix-row loop's bindings: `[j j-init v seed]` with a
/// literal or stepped `j` init. Returns the inits.
fn mat_row_binds(bindings: &[(Pattern, Expr)]) -> Option<(&Expr, &Expr)> {
    let [(jpat, j_init), (vpat, seed)] = bindings else {
        return None;
    };
    if !matches!(jpat, Pattern::Symbol(_)) || !matches!(vpat, Pattern::Symbol(_)) {
        return None;
    }
    if !matches!(j_init, Expr::Literal(Value::Int(_))) && core_call(j_init, "inc", 1).is_none() {
        return None;
    }
    Some((j_init, seed))
}

/// A matrix-row loop's test and step: `(if (>= j m) r
/// (recur (inc j) ...))`. Returns the step's assoc form and the
/// bound.
fn mat_row_test<'e>(
    only: &'e Expr,
    j: usize,
    r: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<(&'e Expr, &'e Expr)> {
    let Expr::If { test, then, els } = only else {
        return None;
    };
    let gt = core_call(test, ">=", 2)?;
    sites.push(site_of(gt));
    // `core_call` pinned two args.
    let (jj, m) = (&gt.args[0], &gt.args[1]);
    if fill_local(jj)? != j || !matches!(m, Expr::Local(_) | Expr::Literal(_)) {
        return None;
    }
    if fill_local(then)? != r {
        return None;
    }
    let Expr::Recur(args) = els.as_ref() else {
        return None;
    };
    // Two args: the recur targets this loop, and anything else is
    // an analyze-time arity error, never a shape.
    let (inc_j, assoc) = (&args[0], &args[1]);
    let inc = fill_step_call(inc_j, "inc", j)?;
    sites.push(site_of(inc));
    Some((assoc, m))
}

/// A matrix-row step's cross-checks: the value's row is the
/// path's, and the counter stays out of the row and factor.
fn mat_row_xcheck(ipe: &Expr, mv: &MatVal, j: usize) -> Option<()> {
    if fill_local(mv.i_side)? != fill_local(ipe)? {
        return None;
    }
    if fill_local(ipe) == Some(j) || fill_local(mv.k_side) == Some(j) {
        return None;
    }
    if matches!(mv.f_side, Expr::Local(idx) if *idx == j) {
        return None;
    }
    Some(())
}

/// A matrix-row step's assoc: `(assoc-in r [i j] v)` with a
/// matched value. Returns the row form and the value.
fn mat_row_assoc<'e>(
    assoc: &'e Expr,
    j: usize,
    r: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<(&'e Expr, MatVal<'e>)> {
    let assoc_call = core_call(assoc, "assoc-in", 3)?;
    sites.push(site_of(assoc_call));
    // `core_call` pinned three args.
    let (rr, path, val) = (
        &assoc_call.args[0],
        &assoc_call.args[1],
        &assoc_call.args[2],
    );
    if fill_local(rr)? != r {
        return None;
    }
    let Expr::VecLit(path, None) = path else {
        return None;
    };
    let [ipe, jpe] = path.as_slice() else {
        return None;
    };
    if fill_local(jpe)? != j || !matches!(ipe, Expr::Local(_)) {
        return None;
    }
    let mv = mat_val(val, j)?;
    for c in mv.calls {
        sites.push(site_of(c));
    }
    mat_row_xcheck(ipe, &mv, j)?;
    Some((ipe, mv))
}

/// A loop kernel's inits evaluate before the loop's locals exist
/// (bound in sequence, a later init may read an earlier binding):
/// each must read only locals bound before the loop, at `vis`.
fn inits_below(bindings: &[(Pattern, Expr)], vis: usize) -> Option<()> {
    bindings
        .iter()
        .all(|(_, init)| reads_below(init, vis))
        .then_some(())
}

/// Whether `e` reads only locals below `vis` (hoistable to a
/// loop's entry).
pub(crate) fn reads_below(e: &Expr, vis: usize) -> bool {
    let ok = !matches!(e, Expr::Local(i) if *i >= vis);
    let mut all = ok;
    crate::aot_front::for_each_child(e, &mut |c| all &= reads_below(c, vis));
    all
}

/// A matrix-row loop (see `try_matrix_row`), with the counter at
/// lexical index `j`.
pub(crate) fn mat_row_shape<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    j: usize,
) -> Option<MatRow<'e>> {
    inits_below(bindings, j)?;
    let r = j + 1;
    let mut sites: Vec<Arc<DirectCall>> = Vec::new();
    let (j_init, seed) = mat_row_binds(bindings)?;
    let [only] = body else {
        return None;
    };
    let (assoc, m) = mat_row_test(only, j, r, &mut sites)?;
    let (ipe, mv) = mat_row_assoc(assoc, j, r, &mut sites)?;
    // The bound, the row picks, the factor and any source matrix
    // but the loop's own evaluate once before the loop: they may
    // read only locals bound before it.
    let self_row = |x: &Expr| matches!(x, Expr::Local(i) if *i == r);
    let below = [m, ipe, mv.k_side, mv.f_side]
        .iter()
        .all(|x| reads_below(x, j));
    let rows = [mv.r1, mv.r2]
        .iter()
        .all(|x| self_row(x) || reads_below(x, j));
    (below && rows).then_some(())?;
    Some(MatRow {
        j_init,
        seed,
        m,
        i: ipe,
        k: mv.k_side,
        f: mv.f_side,
        r1: mv.r1,
        r2: mv.r2,
        op: mv.op,
        op2: mv.op2,
        a_first: mv.a_first,
        f_first: mv.f_first,
        sites,
    })
}

/// A RED-gateway reduce's matched parts (see [`try_redgw_reduce`]):
/// the driver's two callee globals plus the `conj` site (the
/// callees' bodies match at run time, against the current roots).
struct RedGw {
    advance_var: Var,
    arrive_var: Var,
    conj: Arc<DirectCall>,
}

/// The RED fields by role, as indices into the program's own
/// keywords (the arrive destructure's order, then the clock).
const RK_WQN: usize = 0;
const RK_WQD: usize = 1;
const RK_Q: usize = 7;
const RK_AVG: usize = 8;
const RK_COUNT: usize = 9;
const RK_RNG: usize = 10;
const RK_NOW: usize = 11;
/// The two verdict lines by role.
const RL_DROP: usize = 0;
const RL_ENQ: usize = 1;

/// A RED match in progress: the bypassed core sites plus what the
/// program names for itself — its field keywords, verdict lines
/// and LCG literals. Each binds at first sight; every later use
/// must repeat it (a different keyword where the source reuses a
/// field is a different program and declines).
#[derive(Default)]
struct RedCx {
    sites: Vec<Arc<DirectCall>>,
    keys: [Option<Value>; 12],
    lines: [Option<Value>; 2],
    lcg: Option<(i64, i64)>,
}

impl RedCx {
    /// A keyword literal naming field `key`.
    fn key(&mut self, e: &Expr, key: usize) -> Option<()> {
        let Expr::Literal(v @ Value::Keyword(_)) = e else {
            return None;
        };
        self.bind_key(v, key)
    }

    /// Bind field `key` to keyword `v`, or check it repeats.
    fn bind_key(&mut self, v: &Value, key: usize) -> Option<()> {
        Self::bind(&mut self.keys[key], v)
    }

    /// A string literal naming verdict line `line`.
    fn line(&mut self, e: &Expr, line: usize) -> Option<()> {
        let Expr::Literal(v @ Value::Str(_)) = e else {
            return None;
        };
        Self::bind(&mut self.lines[line], v)
    }

    fn bind(slot: &mut Option<Value>, v: &Value) -> Option<()> {
        match slot {
            Some(seen) => (*seen == *v).then_some(()),
            None => {
                *slot = Some(v.clone());
                Some(())
            }
        }
    }

    /// Everything the program named, or `None` unless every field
    /// keyword is distinct (the native state keeps one slot per
    /// field, so two roles sharing a key would alias in the source
    /// but not natively).
    fn captured(&self) -> Option<RedNames> {
        let keys: Vec<Value> = self.keys.iter().cloned().collect::<Option<_>>()?;
        for (i, k) in keys.iter().enumerate() {
            if keys[..i].contains(k) {
                return None;
            }
        }
        let drop_s = self.lines[0].clone()?;
        let enq_s = self.lines[1].clone()?;
        Some(RedNames {
            keys,
            drop_s,
            enq_s,
            lcg: self.lcg?,
        })
    }
}

/// What a matched RED program names for itself (see [`RedCx`]).
pub(crate) struct RedNames {
    /// The twelve field keywords, in role order.
    pub(crate) keys: Vec<Value>,
    /// The drop and enqueue verdict lines.
    pub(crate) drop_s: Value,
    pub(crate) enq_s: Value,
    /// The LCG step's multiplier and increment.
    pub(crate) lcg: (i64, i64),
}

/// A `DirectNative` core call's args (its site pushed): `None`
/// unless the head still names core `name` at `argc`.
fn red_dn<'e, const N: usize>(e: &'e Expr, name: &str, cx: &mut RedCx) -> Option<&'e [Expr; N]> {
    let c = core_call(e, name, N)?;
    cx.sites.push(site_of(c));
    call_args::<N>(c)
}

/// A local pinned to its slot, keyword, int, or string literal.
fn red_loc(e: &Expr, want: usize) -> Option<()> {
    if fill_local(e)? == want {
        Some(())
    } else {
        None
    }
}

fn red_int(e: &Expr, want: i64) -> Option<()> {
    if matches!(e, Expr::Literal(Value::Int(n)) if *n == want) {
        Some(())
    } else {
        None
    }
}

/// `(:key slot)`: a literal-keyword invoke of one local (the
/// keyword is the program's own field `key`, see [`RedCx::key`]).
fn red_kw_call(e: &Expr, key: usize, slot: usize, cx: &mut RedCx) -> Option<()> {
    let Expr::Invoke { head, args, .. } = e else {
        return None;
    };
    let [arg] = args.as_slice() else {
        return None;
    };
    cx.key(head, key)?;
    red_loc(arg, slot)
}

/// A strict `:keys` destructure: exactly the fields `keys` in
/// order, no defaults or extras, the whole map bound (`:as`).
fn redgw_keys(mp: &crate::expr::MapPattern, keys: &[usize], cx: &mut RedCx) -> Option<()> {
    redgw_keys_plain(mp)?;
    if mp.keys.len() != keys.len() {
        return None;
    }
    for (kb, &key) in mp.keys.iter().zip(keys.iter()) {
        if kb.required || !matches!(kb.key, Value::Keyword(_)) {
            return None;
        }
        cx.bind_key(&kb.key, key)?;
    }
    Some(())
}

/// A `:keys` destructure with no defaults, extras, or outlets.
fn redgw_keys_plain(mp: &crate::expr::MapPattern) -> Option<()> {
    if !mp.entries.is_empty()
        || !mp.extra_keys.is_empty()
        || mp.as_sym.is_none()
        || !mp.or.is_empty()
        || mp.select.is_some()
        || mp.all.is_some()
        || mp.excess.is_some()
        || mp.missing.is_some()
    {
        return None;
    }
    Some(())
}

/// A strict two-symbol sequential destructure.
fn redgw_pair(pat: &Pattern) -> Option<()> {
    let Pattern::Vec(vp) = pat else {
        return None;
    };
    if vp.rest.is_some() || vp.as_sym.is_some() {
        return None;
    }
    if vp.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) && vp.fixed.len() == 2 {
        Some(())
    } else {
        None
    }
}

/// The RED driver: `(fn [[st o] t] (let [[st2 line]
/// (arrive (advance st t))] [st2 (conj o line)]))`. Locals number
/// per top-level form, so the frame floats with `st` (`o`, `t`,
/// `st2`, `line` follow consecutively). A call argument always
/// analyzes natively (no `fn` destructure expansion), so only this
/// shape reaches the hook.
fn redgw_driver_shape(fun: &FunExpr) -> Option<(Var, Var, Arc<DirectCall>)> {
    let inner = redgw_driver_head(fun)?;
    let ((advance, arrive), st, ret) = redgw_driver_call(inner)?;
    let conj = redgw_driver_ret(ret, st)?;
    Some((advance, arrive, conj))
}

/// The driver's params plus the outer accumulator destructure.
fn redgw_driver_head(fun: &FunExpr) -> Option<&Expr> {
    let [arity] = &fun.arities[..] else {
        return None;
    };
    if arity.rest.is_some() {
        return None;
    }
    let [acc_pat, t_pat] = arity.fixed.as_slice() else {
        return None;
    };
    redgw_pair(acc_pat)?;
    if !matches!(t_pat, Pattern::Symbol(_)) {
        return None;
    }
    let [inner] = arity.body.as_slice() else {
        return None;
    };
    Some(inner)
}

/// The driver's `(arrive (advance st t))` call pair.
fn redgw_driver_call(inner: &Expr) -> Option<((Var, Var), usize, &Expr)> {
    let Expr::Let { bindings, body } = inner else {
        return None;
    };
    let [(res_bpat, res_init)] = bindings.as_slice() else {
        return None;
    };
    redgw_pair(res_bpat)?;
    let Expr::Invoke { head, args, .. } = res_init else {
        return None;
    };
    let Expr::Global(arrive) = head.as_ref() else {
        return None;
    };
    let [adv_call] = args.as_slice() else {
        return None;
    };
    let Expr::Invoke { head, args, .. } = adv_call else {
        return None;
    };
    let Expr::Global(advance) = head.as_ref() else {
        return None;
    };
    let [st_e, t_e] = args.as_slice() else {
        return None;
    };
    // Locals number per top-level form, so the frame floats: `st`
    // anchors it (`o`, `t`, `st2`, `line` follow consecutively).
    let st = fill_local(st_e)?;
    red_loc(t_e, st + 2)?;
    let [ret] = body.as_slice() else {
        return None;
    };
    Some(((advance.clone(), arrive.clone()), st, ret))
}

/// The driver's `[st2 (conj o line)]` return (the `conj` site).
fn redgw_driver_ret(ret: &Expr, st: usize) -> Option<Arc<DirectCall>> {
    let Expr::VecLit(pair, None) = ret else {
        return None;
    };
    let [st2_e, conj_e] = pair.as_slice() else {
        return None;
    };
    red_loc(st2_e, st + 3)?;
    let conj = core_call(conj_e, "conj", 2)?;
    let [o_e, line_e] = call_args::<2>(conj)?;
    red_loc(o_e, st + 1)?;
    red_loc(line_e, st + 4)?;
    Some(site_of(conj))
}

/// The advance tick loop: `(loop [q (:q st) avg (:avg st) now
/// (:now st)] (if (> now t) (assoc st :q q :avg avg :now now)
/// (if (pos? q) (recur (dec q) avg (inc now)) (recur q (quot (*
/// avg (- wqd wqn)) wqd) (inc now)))))`.
fn redgw_advance_shape(arity: &Arity, cx: &mut RedCx) -> Option<()> {
    let ife = redgw_advance_head(arity, cx)?;
    let tick = redgw_advance_exit(ife, cx)?;
    redgw_advance_tick(tick, cx)
}

/// Three plain-symbol loop bindings.
fn redgw_sym3(pq: &Pattern, pa: &Pattern, pn: &Pattern) -> Option<()> {
    if !matches!(pq, Pattern::Symbol(_))
        || !matches!(pa, Pattern::Symbol(_))
        || !matches!(pn, Pattern::Symbol(_))
    {
        return None;
    }
    Some(())
}

/// The advance params plus the tick-loop bindings.
fn redgw_advance_head<'e>(arity: &'e Arity, cx: &mut RedCx) -> Option<&'e Expr> {
    if arity.rest.is_some() {
        return None;
    }
    let [map_pat, t_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let Pattern::Map(mp) = map_pat else {
        return None;
    };
    if !matches!(t_pat, Pattern::Symbol(_)) {
        return None;
    }
    redgw_keys(mp, &[RK_WQN, RK_WQD], cx)?;
    let [loope] = arity.body.as_slice() else {
        return None;
    };
    let Expr::Loop { bindings, body } = loope else {
        return None;
    };
    let [(pq, iq), (pa, ia), (pn, ine)] = bindings.as_slice() else {
        return None;
    };
    redgw_sym3(pq, pa, pn)?;
    red_kw_call(iq, RK_Q, 2, cx)?;
    red_kw_call(ia, RK_AVG, 2, cx)?;
    red_kw_call(ine, RK_NOW, 2, cx)?;
    let [ife] = &body[..] else {
        return None;
    };
    Some(ife)
}

/// The advance exit: `(> now t)` plus the state `assoc`.
fn redgw_advance_exit<'e>(ife: &'e Expr, cx: &mut RedCx) -> Option<&'e Expr> {
    let Expr::If { test, then, els } = ife else {
        return None;
    };
    redgw_advance_gt(test, cx)?;
    redgw_advance_assoc(then, cx)?;
    Some(els)
}

/// The `(> now t)` exit test.
fn redgw_advance_gt(test: &Expr, cx: &mut RedCx) -> Option<()> {
    let [now_e, t_e] = red_dn::<2>(test, ">", cx)?;
    red_loc(now_e, 6)?;
    red_loc(t_e, 3)?;
    Some(())
}

/// The exit `(assoc st :q q :avg avg :now now)`.
fn redgw_advance_assoc(then: &Expr, cx: &mut RedCx) -> Option<()> {
    let [st_e, qk, q_e, avgk, avg_e, nowk, now_e] = red_dn::<7>(then, "assoc", cx)?;
    red_loc(st_e, 2)?;
    cx.key(qk, RK_Q)?;
    red_loc(q_e, 4)?;
    cx.key(avgk, RK_AVG)?;
    red_loc(avg_e, 5)?;
    cx.key(nowk, RK_NOW)?;
    red_loc(now_e, 6)?;
    Some(())
}

/// The advance tick: the `(pos? q)` split plus both `recur`s.
fn redgw_advance_tick(tick: &Expr, cx: &mut RedCx) -> Option<()> {
    let Expr::If { test, then, els } = tick else {
        return None;
    };
    redgw_advance_pos(test, cx)?;
    let [dec_e, avg_e, inc_e] = recur_args::<3>(then)?;
    redgw_advance_dec(dec_e, avg_e, inc_e, cx)?;
    let [q_e, quot_e, inc_e] = recur_args::<3>(els)?;
    red_loc(q_e, 4)?;
    redgw_advance_quot(quot_e, cx)?;
    redgw_advance_inc(inc_e, cx)
}

/// The `(pos? q)` serving test.
fn redgw_advance_pos(test: &Expr, cx: &mut RedCx) -> Option<()> {
    let [q_e] = red_dn::<1>(test, "pos?", cx)?;
    red_loc(q_e, 4)?;
    Some(())
}

/// The decay `(quot (* avg (- wqd wqn)) wqd)`.
fn redgw_advance_quot(quot_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [mul_e, wqd_e] = red_dn::<2>(quot_e, "quot", cx)?;
    let [avg_e, sub_e] = red_dn::<2>(mul_e, "*", cx)?;
    red_loc(avg_e, 5)?;
    redgw_advance_sub(sub_e, cx)?;
    red_loc(wqd_e, 1)?;
    Some(())
}

/// The serving tick's `(recur (dec q) avg (inc now))`.
fn redgw_advance_dec(dec_e: &Expr, avg_e: &Expr, inc_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [q_e] = red_dn::<1>(dec_e, "dec", cx)?;
    red_loc(q_e, 4)?;
    red_loc(avg_e, 5)?;
    redgw_advance_inc(inc_e, cx)
}

/// The shared `(- wqd wqn)` decay factor.
fn redgw_advance_sub(sub_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [wqd_e, wqn_e] = red_dn::<2>(sub_e, "-", cx)?;
    red_loc(wqd_e, 1)?;
    red_loc(wqn_e, 0)?;
    Some(())
}

/// The shared `(inc now)` clock step.
fn redgw_advance_inc(inc_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [now_e] = red_dn::<1>(inc_e, "inc", cx)?;
    red_loc(now_e, 6)?;
    Some(())
}

/// An arrive assoc value: a local, a literal int, or the one
/// `(inc q)` queue step.
#[derive(Clone, Copy)]
enum RedVal {
    Loc(usize),
    Int(i64),
    IncQ,
}

/// An arrive `[(assoc st ...) line]` return: the assoc's pairs
/// after the state local (its site pushed), then the line string.
fn redgw_ret(e: &Expr, pairs: &[(usize, RedVal)], line: usize, cx: &mut RedCx) -> Option<()> {
    let Expr::VecLit(pair, None) = e else {
        return None;
    };
    let [assoc_e, line_e] = pair.as_slice() else {
        return None;
    };
    cx.line(line_e, line)?;
    let assoc = core_call(assoc_e, "assoc", 1 + pairs.len() * 2)?;
    cx.sites.push(site_of(assoc));
    let assoc = assoc.args.as_slice();
    red_loc(&assoc[0], 11)?;
    for (chunk, (key, want)) in assoc[1..].chunks_exact(2).zip(pairs.iter()) {
        cx.key(&chunk[0], *key)?;
        match (want, &chunk[1]) {
            (RedVal::Loc(slot), v) => red_loc(v, *slot)?,
            (RedVal::Int(n), v) => red_int(v, *n)?,
            (RedVal::IncQ, v) => redgw_incq(v, cx)?,
        }
    }
    Some(())
}

/// The queue `(inc q)` assoc value.
fn redgw_incq(v: &Expr, cx: &mut RedCx) -> Option<()> {
    let [q_e] = red_dn::<1>(v, "inc", cx)?;
    red_loc(q_e, 7)?;
    Some(())
}

/// The arrive cond: the averaged `avg` let, the `cap`/`mn`/`mx`
/// guards, and the `:else` count/rng lets (the two scale globals
/// thread through by identity; `q`/`avg`/`count`/`rng` rebind in
/// order at slots 12-16).
fn redgw_arrive_shape(arity: &Arity, cx: &mut RedCx) -> Option<(Var, Var)> {
    let (scale_var, if1) = redgw_arrive_avg(arity, cx)?;
    let scale_id = scale_var.id;
    let els = redgw_arrive_cap(if1, cx)?;
    let els = redgw_arrive_mn(els, scale_id, cx)?;
    let els = redgw_arrive_mx(els, scale_id, cx)?;
    let if5 = redgw_arrive_car(els, scale_id, cx)?;
    let rnglet = redgw_arrive_cpa(if5, cx)?;
    let (mod_var, if6) = redgw_arrive_rng(rnglet, cx)?;
    redgw_arrive_draw(if6, mod_var.id, cx)?;
    Some((scale_var, mod_var))
}

/// The arrive params plus the averaged-`avg` let (slots: the
/// eleven keys at 0-10, `st` at 11, the lets below).
fn redgw_arrive_avg<'e>(arity: &'e Arity, cx: &mut RedCx) -> Option<(Var, &'e Expr)> {
    if arity.rest.is_some() {
        return None;
    }
    let [map_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let Pattern::Map(mp) = map_pat else {
        return None;
    };
    redgw_keys(mp, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], cx)?;
    let [lete] = arity.body.as_slice() else {
        return None;
    };
    let Expr::Let { bindings, body } = lete else {
        return None;
    };
    let [(avg_pat, avg_init)] = bindings.as_slice() else {
        return None;
    };
    if !matches!(avg_pat, Pattern::Symbol(_)) {
        return None;
    }
    let scale_var = redgw_arrive_avg_init(avg_init, cx)?;
    let [if1] = body.as_slice() else {
        return None;
    };
    Some((scale_var, if1))
}

/// The averaged `avg`: `(quot (+ (* avg (- wqd wqn)) (* wqn q
/// SCALE)) wqd)` (binds the scale global).
fn redgw_arrive_avg_init(avg_init: &Expr, cx: &mut RedCx) -> Option<Var> {
    let [add_e, wqd_e] = red_dn::<2>(avg_init, "quot", cx)?;
    let [mul_e, wqs_e] = red_dn::<2>(add_e, "+", cx)?;
    redgw_arrive_decayed(mul_e, cx)?;
    let scale_var = redgw_arrive_queued(wqs_e, cx)?;
    red_loc(wqd_e, 1)?;
    Some(scale_var)
}

/// The decayed `(* avg (- wqd wqn))` half.
fn redgw_arrive_decayed(mul_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [avg_e, sub_e] = red_dn::<2>(mul_e, "*", cx)?;
    red_loc(avg_e, 8)?;
    let [wqd_e, wqn_e] = red_dn::<2>(sub_e, "-", cx)?;
    red_loc(wqd_e, 1)?;
    red_loc(wqn_e, 0)?;
    Some(())
}

/// The queued `(* wqn q SCALE)` half (binds the scale global).
fn redgw_arrive_queued(wqs_e: &Expr, cx: &mut RedCx) -> Option<Var> {
    let [wqn_e, q_e, scale_e] = red_dn::<3>(wqs_e, "*", cx)?;
    red_loc(wqn_e, 0)?;
    red_loc(q_e, 7)?;
    let Expr::Global(scale_var) = scale_e else {
        return None;
    };
    Some(scale_var.clone())
}

/// The `(= q cap)` guard plus its DROP return.
fn redgw_arrive_cap<'e>(ife: &'e Expr, cx: &mut RedCx) -> Option<&'e Expr> {
    let Expr::If { test, then, els } = ife else {
        return None;
    };
    let [q_e, cap_e] = red_dn::<2>(test, "=", cx)?;
    red_loc(q_e, 7)?;
    red_loc(cap_e, 6)?;
    redgw_ret(
        then,
        &[(RK_AVG, RedVal::Loc(12)), (RK_COUNT, RedVal::Int(0))],
        RL_DROP,
        cx,
    )?;
    Some(els)
}

/// The `(< avg (* mn SCALE))` guard plus its ENQUEUE return.
fn redgw_arrive_mn<'e>(els: &'e Expr, scale_id: u64, cx: &mut RedCx) -> Option<&'e Expr> {
    let (test, then, els) = if_parts(els)?;
    let [avg_e, mns_e] = red_dn::<2>(test, "<", cx)?;
    red_loc(avg_e, 12)?;
    let [mn_e, s_e] = red_dn::<2>(mns_e, "*", cx)?;
    red_loc(mn_e, 2)?;
    redgw_global(s_e, scale_id)?;
    redgw_ret(
        then,
        &[
            (RK_AVG, RedVal::Loc(12)),
            (RK_Q, RedVal::IncQ),
            (RK_COUNT, RedVal::Int(0)),
        ],
        RL_ENQ,
        cx,
    )?;
    Some(els)
}

/// The `(>= avg (* mx SCALE))` guard plus its DROP return.
fn redgw_arrive_mx<'e>(els: &'e Expr, scale_id: u64, cx: &mut RedCx) -> Option<&'e Expr> {
    let (test, then, els) = if_parts(els)?;
    let [avg_e, mxs_e] = red_dn::<2>(test, ">=", cx)?;
    red_loc(avg_e, 12)?;
    let [mx_e, s_e] = red_dn::<2>(mxs_e, "*", cx)?;
    red_loc(mx_e, 3)?;
    redgw_global(s_e, scale_id)?;
    redgw_ret(
        then,
        &[(RK_AVG, RedVal::Loc(12)), (RK_COUNT, RedVal::Int(0))],
        RL_DROP,
        cx,
    )?;
    Some(els)
}

/// The `:else` count/a/r let.
fn redgw_arrive_car<'e>(els: &'e Expr, scale_id: u64, cx: &mut RedCx) -> Option<&'e Expr> {
    let (test, then, els) = if_parts(els)?;
    // A cond's `:else`: any keyword literal (always truthy).
    if !matches!(test, Expr::Literal(Value::Keyword(_))) {
        return None;
    }
    if !matches!(els, Expr::Literal(Value::Nil)) {
        return None;
    }
    let Expr::Let { bindings, body } = then else {
        return None;
    };
    let [(cp, ci), (ap, ai), (rp, ri)] = bindings.as_slice() else {
        return None;
    };
    if !matches!(cp, Pattern::Symbol(_))
        || !matches!(ap, Pattern::Symbol(_))
        || !matches!(rp, Pattern::Symbol(_))
    {
        return None;
    }
    redgw_arrive_count(ci, cx)?;
    redgw_arrive_a(ai, scale_id, cx)?;
    redgw_arrive_r(ri, scale_id, cx)?;
    let [if5] = body.as_slice() else {
        return None;
    };
    Some(if5)
}

/// The `:else` `(inc count)` and `(- avg (* mn SCALE))` lets.
fn redgw_arrive_count(ci: &Expr, cx: &mut RedCx) -> Option<()> {
    let [count_e] = red_dn::<1>(ci, "inc", cx)?;
    red_loc(count_e, 9)?;
    Some(())
}

fn redgw_arrive_a(ai: &Expr, scale_id: u64, cx: &mut RedCx) -> Option<()> {
    let [avg_e, mns_e] = red_dn::<2>(ai, "-", cx)?;
    red_loc(avg_e, 12)?;
    let [mn_e, s_e] = red_dn::<2>(mns_e, "*", cx)?;
    red_loc(mn_e, 2)?;
    redgw_global(s_e, scale_id)?;
    Some(())
}

/// The `:else` `(* (- mx mn) SCALE)` let.
fn redgw_arrive_r(ri: &Expr, scale_id: u64, cx: &mut RedCx) -> Option<()> {
    let [mm_e, s_e] = red_dn::<2>(ri, "*", cx)?;
    let [mx_e, mn_e] = red_dn::<2>(mm_e, "-", cx)?;
    red_loc(mx_e, 3)?;
    red_loc(mn_e, 2)?;
    redgw_global(s_e, scale_id)?;
    Some(())
}

/// The `(>= (* count pn a) (* pd r))` guard plus its DROP return.
fn redgw_arrive_cpa<'e>(if5: &'e Expr, cx: &mut RedCx) -> Option<&'e Expr> {
    let Expr::If { test, then, els } = if5 else {
        return None;
    };
    let [cpa_e, pdr_e] = red_dn::<2>(test, ">=", cx)?;
    redgw_cpa(cpa_e, cx)?;
    redgw_pdr(pdr_e, cx)?;
    redgw_ret(
        then,
        &[(RK_AVG, RedVal::Loc(12)), (RK_COUNT, RedVal::Int(0))],
        RL_DROP,
        cx,
    )?;
    Some(els)
}

/// The shared `(* count pn a)` and `(* pd r)` products.
fn redgw_cpa(cpa_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [count_e, pn_e, a_e] = red_dn::<3>(cpa_e, "*", cx)?;
    red_loc(count_e, 13)?;
    red_loc(pn_e, 4)?;
    red_loc(a_e, 14)?;
    Some(())
}

fn redgw_pdr(pdr_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [pd_e, r_e] = red_dn::<2>(pdr_e, "*", cx)?;
    red_loc(pd_e, 5)?;
    red_loc(r_e, 15)?;
    Some(())
}

/// The rng let: `(mod (+ (* A rng) C) MOD)`, A and C the
/// program's own LCG literals (binds the mod global).
fn redgw_arrive_rng<'e>(rnglet: &'e Expr, cx: &mut RedCx) -> Option<(Var, &'e Expr)> {
    let Expr::Let { bindings, body } = rnglet else {
        return None;
    };
    let [(rp, ri)] = bindings.as_slice() else {
        return None;
    };
    if !matches!(rp, Pattern::Symbol(_)) {
        return None;
    }
    let [add_e, mod_e] = red_dn::<2>(ri, "mod", cx)?;
    redgw_arrive_lcg(add_e, cx)?;
    let Expr::Global(mod_var) = mod_e else {
        return None;
    };
    let [if6] = body.as_slice() else {
        return None;
    };
    Some((mod_var.clone(), if6))
}

/// The LCG `(+ (* A rng) C)` step (A and C captured).
fn redgw_arrive_lcg(add_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [g_e, c_e] = red_dn::<2>(add_e, "+", cx)?;
    let [lcg_e, rng_e] = red_dn::<2>(g_e, "*", cx)?;
    let (Expr::Literal(Value::Int(mul)), Expr::Literal(Value::Int(add))) = (lcg_e, c_e) else {
        return None;
    };
    red_loc(rng_e, 10)?;
    cx.lcg = Some((*mul, *add));
    Some(())
}

/// The final draw: `(< (* rng (- (* pd r) (* count pn a)))
/// (* MOD pn a))` plus the DROP/ENQUEUE returns.
fn redgw_arrive_draw(if6: &Expr, mod_id: u64, cx: &mut RedCx) -> Option<()> {
    let Expr::If { test, then, els } = if6 else {
        return None;
    };
    let [l_e, r_e] = red_dn::<2>(test, "<", cx)?;
    redgw_draw_left(l_e, cx)?;
    redgw_draw_right(r_e, mod_id, cx)?;
    redgw_ret(
        then,
        &[
            (RK_AVG, RedVal::Loc(12)),
            (RK_COUNT, RedVal::Int(0)),
            (RK_RNG, RedVal::Loc(16)),
        ],
        RL_DROP,
        cx,
    )?;
    redgw_ret(
        els,
        &[
            (RK_AVG, RedVal::Loc(12)),
            (RK_Q, RedVal::IncQ),
            (RK_COUNT, RedVal::Loc(13)),
            (RK_RNG, RedVal::Loc(16)),
        ],
        RL_ENQ,
        cx,
    )
}

/// The draw's `(* rng (- (* pd r) (* count pn a)))` half.
fn redgw_draw_left(l_e: &Expr, cx: &mut RedCx) -> Option<()> {
    let [rng_e, diff_e] = red_dn::<2>(l_e, "*", cx)?;
    red_loc(rng_e, 16)?;
    let [pdr_e, cpa_e] = red_dn::<2>(diff_e, "-", cx)?;
    redgw_pdr(pdr_e, cx)?;
    redgw_cpa(cpa_e, cx)?;
    Some(())
}

/// The draw's `(* MOD pn a)` half.
fn redgw_draw_right(r_e: &Expr, mod_id: u64, cx: &mut RedCx) -> Option<()> {
    let [m_e, pn_e, a_e] = red_dn::<3>(r_e, "*", cx)?;
    redgw_global(m_e, mod_id)?;
    red_loc(pn_e, 4)?;
    red_loc(a_e, 14)?;
    Some(())
}

/// A global pinned to its resolved id.
fn redgw_global(e: &Expr, want: u64) -> Option<()> {
    let Expr::Global(v) = e else {
        return None;
    };
    if v.id == want { Some(()) } else { None }
}

/// A RED-gateway reduce's run-time callee match: the bypassed
/// sites plus the two scale globals.
struct RedMatch {
    sites: Vec<crate::vm_ops::Site>,
    scale: Var,
    m: Var,
    names: RedNames,
}

/// Resolve the driver's callee globals against the current roots
/// and shape-check their bodies (see [`redgw_advance_shape`],
/// [`redgw_arrive_shape`]).
fn redgw_match_callees(ev: &mut Evaluator, advance: &Var, arrive: &Var) -> Option<RedMatch> {
    let adv_root = ev.deref_var_cached(advance.id, &advance.sym);
    let adv_c = crate::ext::as_closure(&adv_root)?;
    if adv_c.conveyed.is_some() || adv_c.arities.len() != 1 {
        return None;
    }
    let mut cx = RedCx::default();
    redgw_advance_shape(&adv_c.arities[0], &mut cx)?;
    let arr_root = ev.deref_var_cached(arrive.id, &arrive.sym);
    let arr_c = crate::ext::as_closure(&arr_root)?;
    if arr_c.conveyed.is_some() || arr_c.arities.len() != 1 {
        return None;
    }
    let (scale, m) = redgw_arrive_shape(&arr_c.arities[0], &mut cx)?;
    let names = cx.captured()?;
    Some(RedMatch {
        sites: cx.sites.into_iter().map(crate::vm_ops::Site::new).collect(),
        scale,
        m,
        names,
    })
}

/// A build-time RED-gateway match (see `aot_kern`): the reduce's
/// callee arities come from the program's own single-arity defns
/// (`arity_of` by var id), already known not to be rebound.
pub(crate) fn redgw_static_match(
    call: &DirectCall,
    arity_of: &dyn Fn(u64) -> Option<Arity>,
) -> Option<(Var, Var, RedNames)> {
    let shape = redgw_shape(call)?;
    let mut cx = RedCx::default();
    redgw_advance_shape(&arity_of(shape.advance_var.id)?, &mut cx)?;
    let (scale, m) = redgw_arrive_shape(&arity_of(shape.arrive_var.id)?, &mut cx)?;
    Some((scale, m, cx.captured()?))
}

/// Match `(reduce DRIVER INIT COLL)` over the RED driver (see
/// [`redgw_driver_shape`]).
fn redgw_shape(call: &DirectCall) -> Option<RedGw> {
    let ([f, _init, _coll], Some("reduce")) =
        (call.args.as_slice(), crate::vm_ops::core_name(call))
    else {
        return None;
    };
    let Expr::Fn(fun) = f else {
        return None;
    };
    let (advance_var, arrive_var, conj) = redgw_driver_shape(fun)?;
    Some(RedGw {
        advance_var,
        arrive_var,
        conj,
    })
}

/// A some-compare operand: a destructure part, an outer local, a
/// literal, or `(nth v k)` over outer locals.
enum CmpOperand<'e> {
    Part(usize),
    Outer(&'e Expr),
    Lit(Value),
    Nth(&'e Expr, &'e Expr),
}

/// A some-compare test: boolean combinations over comparisons.
enum CmpTest<'e> {
    And(Vec<CmpTest<'e>>),
    Or(Vec<CmpTest<'e>>),
    Not(Box<CmpTest<'e>>),
    Cmp {
        op: &'e str,
        a: CmpOperand<'e>,
        b: CmpOperand<'e>,
    },
}

/// A some-compare operand: params resolve to parts, anything else
/// must avoid them.
fn cmp_operand<'e>(e: &'e Expr, base: usize, parts: usize) -> Option<CmpOperand<'e>> {
    if let Expr::Local(idx) = e {
        if *idx >= base && *idx < base + parts {
            return Some(CmpOperand::Part(idx - base));
        }
        return Some(CmpOperand::Outer(e));
    }
    if let Expr::Literal(v) = e {
        return Some(CmpOperand::Lit(v.clone()));
    }
    let (v, k, _) = fill_nth_call(e)?;
    // `v` is a local: `fill_nth_call` only matches those.
    if matches!(v, Expr::Local(idx) if *idx >= base && *idx < base + parts) {
        return None;
    }
    if !cmp_key_pure(k, base, parts) {
        return None;
    }
    Some(CmpOperand::Nth(v, k))
}

/// A some-compare nth key: a local, a literal, or `(inc`/`dec`
/// over one) outside the params — pure, so it evaluates once.
fn cmp_key_pure(e: &Expr, base: usize, parts: usize) -> bool {
    match e {
        Expr::Local(idx) => *idx < base || *idx >= base + parts,
        Expr::Literal(_) => true,
        _ => {
            let Some(call) = core_call(e, "inc", 1).or_else(|| core_call(e, "dec", 1)) else {
                return false;
            };
            call.args.len() == 1 && cmp_key_pure(&call.args[0], base, parts)
        }
    }
}

/// Fused some-compare sites compiled (test-only firing witness).
#[cfg(test)]
static SOME_COMPARE_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Some-compare int-walk items evaluated (test-only witness).
#[cfg(test)]
static SOME_COMPARE_INT_ITEMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fused map-kv some sites compiled (test-only firing witness).
#[cfg(test)]
static SOME_MAP_KV_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fused map-str mapv sites compiled (test-only firing witness).
#[cfg(test)]
static MAPV_MAP_STR_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fused probe-table lets compiled (test-only firing witness).
#[cfg(test)]
static TABLE_PROBES_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fused matrix-row loops compiled (test-only firing witness).
#[cfg(test)]
static MAT_ROW_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Memoized recursions compiled (test-only firing witness).
#[cfg(test)]
static MEMO_REC_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fused backtracking searches compiled (test-only firing witness).
#[cfg(test)]
static NQ_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A test-only witness counter per test thread: the shared
/// kernel cores count from the interpreter and the AOT entry
/// points alike, and tests run in parallel, so a "did not run"
/// check must not see another test's runs. Same `load` /
/// `fetch_add` face as the atomic counters.
#[cfg(test)]
pub(crate) struct ThreadCounter(&'static std::thread::LocalKey<std::cell::Cell<u64>>);

#[cfg(test)]
impl ThreadCounter {
    pub(crate) fn load(&self, _: std::sync::atomic::Ordering) -> u64 {
        self.0.with(std::cell::Cell::get)
    }

    pub(crate) fn fetch_add(&self, n: u64, _: std::sync::atomic::Ordering) -> u64 {
        self.0.with(|c| c.replace(c.get() + n))
    }
}

/// Native backtracking runs executed (test-only runtime witness).
#[cfg(test)]
pub(crate) static NQ_RAN: ThreadCounter = ThreadCounter(&NQ_RAN_TL);
#[cfg(test)]
thread_local! {
    static NQ_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fused kd-visit range searches compiled (test-only witness).
#[cfg(test)]
static KD_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Native kd-visit runs executed (test-only runtime witness).
#[cfg(test)]
pub(crate) static KD_RAN: ThreadCounter = ThreadCounter(&KD_RAN_TL);
#[cfg(test)]
thread_local! {
    static KD_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fused partition builds compiled (test-only witness).
#[cfg(test)]
static PT_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Native partition runs executed (test-only runtime witness:
/// firing compiles the hook, running proves the driver).
#[cfg(test)]
pub(crate) static PT_RAN: ThreadCounter = ThreadCounter(&PT_RAN_TL);
#[cfg(test)]
thread_local! {
    static PT_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fused accumulates compiled (test-only witness).
#[cfg(test)]
static BWACC_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Native accumulate runs executed (test-only runtime witness).
#[cfg(test)]
pub(crate) static BWACC_RAN: ThreadCounter = ThreadCounter(&BWACC_RAN_TL);
#[cfg(test)]
thread_local! {
    static BWACC_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fused RED-gateway reduces compiled (test-only witness).
#[cfg(test)]
static REDGW_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Native RED-gateway walks executed (test-only runtime witness).
#[cfg(test)]
pub(crate) static REDGW_RAN: ThreadCounter = ThreadCounter(&REDGW_RAN_TL);
#[cfg(test)]
thread_local! {
    static REDGW_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// Fused BFS loops compiled (test-only witness).
#[cfg(test)]
static BFS_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Fused level-order queue loops compiled (test-only witness).
#[cfg(test)]
static TSLEVEL_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Native level-order drains executed (test-only runtime witness).
#[cfg(test)]
pub(crate) static TSLEVEL_RAN: ThreadCounter = ThreadCounter(&TSLEVEL_RAN_TL);
#[cfg(test)]
thread_local! {
    static TSLEVEL_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// Fused preorder tree builds compiled (test-only witness).
#[cfg(test)]
static TSBUILD_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Native preorder builds executed (test-only runtime witness).
#[cfg(test)]
pub(crate) static TSBUILD_RAN: ThreadCounter = ThreadCounter(&TSBUILD_RAN_TL);
#[cfg(test)]
thread_local! {
    static TSBUILD_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fused xis compiled (test-only witness).
#[cfg(test)]
static BWXIS_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Native xis runs executed (test-only runtime witness).
#[cfg(test)]
pub(crate) static BWXIS_RAN: ThreadCounter = ThreadCounter(&BWXIS_RAN_TL);
#[cfg(test)]
thread_local! {
    static BWXIS_RAN_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fused doseq-print loops compiled (test-only firing witness).
#[cfg(test)]
static DOSEQ_PRINT_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A some-compare `and`'s expansion: `(let [g a] (if g b g))` in
/// either branch order is handled by the caller chaining; this
/// matches one level.
fn cmp_and_shape(e: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Let { bindings, body } = e else {
        return None;
    };
    let [(Pattern::Symbol(_), a)] = bindings.as_slice() else {
        return None;
    };
    let [b] = body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = b else {
        return None;
    };
    let g = fill_local(test)?;
    if fill_local(then) == Some(g) {
        return None;
    }
    if fill_local(els)? != g {
        return None;
    }
    Some((a, then))
}

/// A some-compare test: comparisons over parts, outer locals,
/// literals, and outer `(nth v k)`, combined with `and`/`or`/`not`.
/// Every direct call joins `sites`.
fn cmp_test<'e>(
    e: &'e Expr,
    base: usize,
    parts: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<CmpTest<'e>> {
    if let Some(call) = core_call(e, "not", 1) {
        sites.push(site_of(call));
        // `core_call` pinned one arg.
        let x = &call.args[0];
        return Some(CmpTest::Not(Box::new(cmp_test(x, base, parts, sites)?)));
    }
    if let Some((a, b, g)) = fill_or_shape(e) {
        // `(or A g)` and `(and A g)` expand identically; decline.
        if fill_local(b) == Some(g) {
            return None;
        }
        return Some(CmpTest::Or(vec![
            cmp_test(a, base, parts, sites)?,
            cmp_test(b, base, parts, sites)?,
        ]));
    }
    if let Some((a, b)) = cmp_and_shape(e) {
        return Some(CmpTest::And(vec![
            cmp_test(a, base, parts, sites)?,
            cmp_test(b, base, parts, sites)?,
        ]));
    }
    let call = core_call(e, "=", 2)
        .or_else(|| core_call(e, "not=", 2))
        .or_else(|| core_call(e, "<", 2))
        .or_else(|| core_call(e, ">", 2))
        .or_else(|| core_call(e, "<=", 2))
        .or_else(|| core_call(e, ">=", 2))?;
    sites.push(site_of(call));
    // `core_call` pinned two args.
    let (a, b) = (&call.args[0], &call.args[1]);
    let op = crate::vm_ops::core_name(call)?;
    Some(CmpTest::Cmp {
        op,
        a: cmp_operand(a, base, parts)?,
        b: cmp_operand(b, base, parts)?,
    })
}

/// A resolved some-compare operand: a part, an outer read, a
/// literal, or a validated `(nth v k)` row.
enum CmpOpnd {
    Part(usize),
    Outer(usize),
    Lit(Value),
    Nth(usize),
}

/// A resolved some-compare test.
enum CmpT {
    And(Vec<CmpT>),
    Or(Vec<CmpT>),
    Not(Box<CmpT>),
    Cmp { op: CmpKind, a: CmpOpnd, b: CmpOpnd },
}

/// An `Int`-only some-compare operand: an entry part, a
/// per-call outer or `nth` value, or an `Int` literal. The
/// skeleton compiles once; each call fills the per-call slots.
#[derive(Clone, Copy)]
enum CmpSlot {
    Part(usize),
    Outer(usize),
    Nth(usize),
    Imm(i64),
}

/// A flattened `Int`-only test: postfix ops with jump targets for
/// short-circuiting.
struct CmpFlat {
    ops: Vec<CmpFlatOp>,
}

/// One flattened op: a comparison pushing its result, a jump on the
/// top of stack, or a negation.
enum CmpFlatOp {
    Cmp { op: CmpKind, a: CmpSlot, b: CmpSlot },
    JumpIfFalse(usize),
    JumpIfTrue(usize),
    Not,
}

/// Flatten one `and`/`or` junction's arms with short-circuit
/// jumps to the shared end.
fn cmp_flatten_junction(
    arms: &[CmpT],
    ops: &mut Vec<CmpFlatOp>,
    depth: usize,
    is_and: bool,
) -> Option<()> {
    let mut jumps = Vec::with_capacity(arms.len());
    for (k, a) in arms.iter().enumerate() {
        cmp_flatten(a, ops, depth + 1)?;
        if k + 1 < arms.len() {
            jumps.push(ops.len());
            if is_and {
                ops.push(CmpFlatOp::JumpIfFalse(0));
            } else {
                ops.push(CmpFlatOp::JumpIfTrue(0));
            }
        }
    }
    let end = ops.len();
    for j in jumps {
        ops[j] = if is_and {
            CmpFlatOp::JumpIfFalse(end)
        } else {
            CmpFlatOp::JumpIfTrue(end)
        };
    }
    Some(())
}

/// Flatten a resolved test to postfix ops (`None` past the
/// evaluator's stack depth, or for a non-`Int` literal, which
/// keeps the general road).
fn cmp_flatten(t: &CmpT, ops: &mut Vec<CmpFlatOp>, depth: usize) -> Option<()> {
    if depth > 32 {
        return None;
    }
    match t {
        CmpT::And(arms) => cmp_flatten_junction(arms, ops, depth, true)?,
        CmpT::Or(arms) => cmp_flatten_junction(arms, ops, depth, false)?,
        CmpT::Not(x) => {
            cmp_flatten(x, ops, depth + 1)?;
            ops.push(CmpFlatOp::Not);
        }
        CmpT::Cmp { op, a, b } => ops.push(CmpFlatOp::Cmp {
            op: *op,
            a: cmp_slot(a)?,
            b: cmp_slot(b)?,
        }),
    }
    Some(())
}

/// One resolved operand as a per-call slot.
fn cmp_slot(o: &CmpOpnd) -> Option<CmpSlot> {
    match o {
        CmpOpnd::Part(i) => Some(CmpSlot::Part(*i)),
        CmpOpnd::Outer(i) => Some(CmpSlot::Outer(*i)),
        CmpOpnd::Lit(Value::Int(n)) => Some(CmpSlot::Imm(*n)),
        CmpOpnd::Lit(_) => None,
        CmpOpnd::Nth(i) => Some(CmpSlot::Nth(*i)),
    }
}

/// One slot's value: parts read on demand through `memo` (a
/// short-circuiting test skips the parts it never compares).
fn cmp_slot_val(
    o: &CmpSlot,
    entry: &Vector,
    memo: &mut [Option<i64>; 8],
    ovals: &[i64],
    nvals: &[i64],
) -> Option<i64> {
    match o {
        CmpSlot::Part(i) => {
            if let Some(n) = memo[*i] {
                return Some(n);
            }
            let n = entry.get_int(*i)?;
            memo[*i] = Some(n);
            Some(n)
        }
        CmpSlot::Outer(i) => Some(ovals[*i]),
        CmpSlot::Nth(i) => Some(nvals[*i]),
        CmpSlot::Imm(n) => Some(*n),
    }
}

/// Evaluate flattened ops over an entry row (`None`: a needed
/// part is not an `Int` — the caller runs the general road).
/// No recursion, no allocation.
fn cmp_flat_eval_static(
    t: &CmpFlat,
    entry: &Vector,
    memo: &mut [Option<i64>; 8],
    ovals: &[i64],
    nvals: &[i64],
) -> Option<bool> {
    let mut stack = [false; 64];
    let mut top = 0;
    let mut pc = 0;
    while pc < t.ops.len() {
        match &t.ops[pc] {
            CmpFlatOp::Cmp { op, a, b } => {
                let x = cmp_slot_val(a, entry, memo, ovals, nvals)?;
                let y = cmp_slot_val(b, entry, memo, ovals, nvals)?;
                stack[top] = cmp_apply_int(*op, x, y);
                top += 1;
                pc += 1;
            }
            CmpFlatOp::JumpIfFalse(tgt) => {
                if !stack[top - 1] {
                    pc = *tgt;
                } else {
                    top -= 1;
                    pc += 1;
                }
            }
            CmpFlatOp::JumpIfTrue(tgt) => {
                if stack[top - 1] {
                    pc = *tgt;
                } else {
                    top -= 1;
                    pc += 1;
                }
            }
            CmpFlatOp::Not => {
                stack[top - 1] = !stack[top - 1];
                pc += 1;
            }
        }
    }
    Some(stack[0])
}

/// A some-compare comparison operator.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CmpKind {
    Eq,
    Ne,
    Lt,
    Gt,
    Lte,
    Gte,
}

/// One validated `(nth v k)` row: the borrowed vector or string
/// and the coerced index. Frame-owned, so the walk borrows it.
struct CmpNth<'f> {
    v: &'f Value,
    k: i32,
}

/// A comparable some (see `try_some_compare`): `(some
/// (fn [[a ...]] test) coll)` with a vector pattern and a
/// resolvable test. Returns the collection, the test, the
/// sites, and the part count.
#[allow(clippy::type_complexity)]
fn some_compare_shape<'e>(
    call: &'e DirectCall,
    base: usize,
) -> Option<(
    &'e FunExpr,
    &'e Expr,
    CmpTest<'e>,
    Vec<Arc<DirectCall>>,
    usize,
)> {
    let ([pred, coll], Some("some")) = (call.args.as_slice(), crate::vm_ops::core_name(call))
    else {
        return None;
    };
    let Expr::Fn(fun) = pred else {
        return None;
    };
    // Anonymous only: named fns analyze to `LetFn`, so the display
    // arm never fires alone — it rides the rest check's line.
    let anon = fun.display.contains("/fn--");
    let [arity] = &fun.arities[..] else {
        return None;
    };
    if !anon || arity.rest.is_some() {
        return None;
    }
    let [elem_pat] = arity.fixed.as_slice() else {
        return None;
    };
    let Pattern::Vec(vp) = elem_pat else {
        return None;
    };
    if vp.rest.is_some() || vp.as_sym.is_some() {
        return None;
    }
    if !vp.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let parts = vp.fixed.len();
    if parts == 0 {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let mut sites: Vec<Arc<DirectCall>> = Vec::new();
    let test = cmp_test(body, base, parts, &mut sites)?;
    sites.push(site_of(call));
    Some((fun, coll, test, sites, parts))
}

/// One `try_some_compare` nth-key set: the keys, a plain
/// fallback, or the closure road (a failing computed key
/// replays the ordinary call).
enum CmpKeys {
    Keys(SmallVec<[i32; 4]>),
    Fallback,
    Closure,
}

/// Resolve `try_some_compare` nth keys (effect order: after
/// the collection).
fn some_cmp_keys(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    nths: &[(crate::vm_ops::InPlace, CmpNthKey)],
) -> Result<CmpKeys, Signal> {
    let mut kk: SmallVec<[i32; 4]> = SmallVec::new();
    for (_, key) in nths {
        let kv: Value;
        let kv_ref = match key {
            CmpNthKey::Read(ip) => ip.get(f),
            CmpNthKey::Lit(v) => v,
            CmpNthKey::Exec(op) => match op.eval(ev, f) {
                Ok(v) => {
                    kv = v;
                    &kv
                }
                Err(_) => return Ok(CmpKeys::Closure),
            },
        };
        let Ok(k) = crate::core::nth_index(kv_ref) else {
            return Ok(CmpKeys::Fallback);
        };
        kk.push(k);
    }
    Ok(CmpKeys::Keys(kk))
}

/// The `try_some_compare` `Int`-road skeleton, compiled once
/// (each call only fills its per-call slots).
fn some_cmp_flat(resolved: &CmpT, parts: usize) -> Option<CmpFlat> {
    if parts > 8 {
        return None;
    }
    let mut ops = Vec::new();
    cmp_flatten(resolved, &mut ops, 0).map(|()| CmpFlat { ops })
}

/// One `try_some_compare` closure road: the ordinary call
/// through the compiled closure on the evaluated collection.
fn some_cmp_closure(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    span: Span,
    fun_op: &Exec,
    cur: Value,
) -> Result<Value, Signal> {
    let f_val = fun_op(ev, f)?;
    ev.with_native_span(span, |ev| {
        crate::seqs::native_some_owned(ev, smallvec::SmallVec::from_vec(vec![f_val, cur]))
            .map_err(|e| ev.throw(e))
    })
}

/// `try_some_compare` per-call `Int` values for the static
/// road (`None` anywhere keeps the general road for every
/// entry).
#[allow(clippy::type_complexity)]
fn some_cmp_flats(
    outers: &[crate::vm_ops::InPlace],
    rows: &[CmpNth],
    f: &Frame<'_>,
) -> Option<(SmallVec<[i64; 8]>, SmallVec<[i64; 8]>)> {
    let mut ovals: SmallVec<[i64; 8]> = SmallVec::new();
    for ip in outers {
        match ip.get(f) {
            Value::Int(n) => ovals.push(*n),
            _ => return None,
        }
    }
    let mut nvals: SmallVec<[i64; 8]> = SmallVec::new();
    for row in rows {
        match row.v {
            Value::Vector(v) => {
                nvals.push(usize::try_from(row.k).ok().and_then(|i| v.get_int(i))?);
            }
            _ => return None,
        }
    }
    Some((ovals, nvals))
}

/// One `try_some_compare` general entry: destructure and test
/// without calls per item.
#[allow(clippy::too_many_arguments)]
fn some_cmp_general(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    entry: &Value,
    parts: usize,
    ps: &mut Vec<Value>,
    resolved: &CmpT,
    outers: &[crate::vm_ops::InPlace],
    rows: &[CmpNth],
) -> Result<bool, crate::error::NativeError> {
    cmp_parts(ev, entry, parts, ps)?;
    cmp_test_eval(ev, f, resolved, ps, outers, rows)
}

/// One `try_some_compare` entry: the static road when it
/// decides, else the general road.
#[allow(clippy::too_many_arguments)]
fn some_cmp_entry(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    entry: &Value,
    ops: Option<&CmpFlat>,
    parts: usize,
    pmemo: &mut [Option<i64>; 8],
    ovals: &[i64],
    nvals: &[i64],
    ps: &mut Vec<Value>,
    resolved: &CmpT,
    outers: &[crate::vm_ops::InPlace],
    rows: &[CmpNth],
) -> Result<bool, crate::error::NativeError> {
    if let Some(t) = ops {
        #[cfg(test)]
        SOME_COMPARE_INT_ITEMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(hit) = cmp_entry_static(t, entry, parts, pmemo, ovals, nvals) {
            return Ok(hit);
        }
    }
    some_cmp_general(ev, f, entry, parts, ps, resolved, outers, rows)
}

/// A `try_some_compare` map walk: entries direct, like the
/// native (an early hit never builds the rest).
#[allow(clippy::too_many_arguments)]
fn some_cmp_map(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    m: &Map,
    ops: Option<&CmpFlat>,
    parts: usize,
    pmemo: &mut [Option<i64>; 8],
    ovals: &[i64],
    nvals: &[i64],
    ps: &mut Vec<Value>,
    resolved: &CmpT,
    outers: &[crate::vm_ops::InPlace],
    rows: &[CmpNth],
) -> Result<bool, Signal> {
    for (key, value) in m.iter() {
        let entry = clj_value::map_entry(key.clone(), value.clone());
        if some_cmp_entry(
            ev, f, &entry, ops, parts, pmemo, ovals, nvals, ps, resolved, outers, rows,
        )
        .map_err(|e| ev.throw(e))?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A `try_some_compare` vector walk: entries borrow in place
/// (no iterator clones).
#[allow(clippy::too_many_arguments)]
fn some_cmp_vec(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    v: &Vector,
    ops: Option<&CmpFlat>,
    parts: usize,
    pmemo: &mut [Option<i64>; 8],
    ovals: &[i64],
    nvals: &[i64],
    ps: &mut Vec<Value>,
    resolved: &CmpT,
    outers: &[crate::vm_ops::InPlace],
    rows: &[CmpNth],
) -> Result<bool, Signal> {
    let mut found = false;
    let len = v.len();
    let mut i = 0;
    while i < len && !found {
        // `i < len`, so the read always lands: the `Option` only
        // threads the entry error outward.
        v.read_at(i, |entry| {
            Some(
                some_cmp_entry(
                    ev, f, entry, ops, parts, pmemo, ovals, nvals, ps, resolved, outers, rows,
                )
                .map(|hit| {
                    found = hit;
                }),
            )
        })
        .map(|r| r.map_err(|e| ev.throw(e)))
        .transpose()?;
        i += 1;
    }
    Ok(found)
}

/// A `try_some_compare` seq walk: step until the first hit.
#[allow(clippy::too_many_arguments)]
fn some_cmp_seq(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    cur: Value,
    ops: Option<&CmpFlat>,
    parts: usize,
    pmemo: &mut [Option<i64>; 8],
    ovals: &[i64],
    nvals: &[i64],
    ps: &mut Vec<Value>,
    resolved: &CmpT,
    outers: &[crate::vm_ops::InPlace],
    rows: &[CmpNth],
) -> Result<bool, Signal> {
    use crate::seqs::{Walk, walk_seq};
    let mut found = false;
    walk_seq(ev, cur, |ev, head| {
        if let Some(t) = ops {
            #[cfg(test)]
            SOME_COMPARE_INT_ITEMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some(hit) = cmp_entry_static(t, head, parts, pmemo, ovals, nvals) {
                if hit {
                    found = true;
                    return Ok(Walk::Stop);
                }
                return Ok(Walk::Continue);
            }
        }
        if some_cmp_general(ev, f, head, parts, ps, resolved, outers, rows)? {
            found = true;
            return Ok(Walk::Stop);
        }
        Ok(Walk::Continue)
    })
    .map_err(|e| ev.throw(e))?;
    Ok(found)
}

/// One `try_some_compare` walk: maps direct, vectors indexed,
/// seqs stepped.
#[allow(clippy::too_many_arguments)]
fn some_cmp_walk(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    span: Span,
    cur: &Value,
    ops: Option<&CmpFlat>,
    parts: usize,
    resolved: &CmpT,
    outers: &[crate::vm_ops::InPlace],
    rows: &[CmpNth],
    ovals: &[i64],
    nvals: &[i64],
) -> Result<Value, Signal> {
    ev.with_native_span(span, |ev| {
        let mut ps = Vec::with_capacity(parts);
        let mut pmemo: [Option<i64>; 8] = [None; 8];
        let found = if let Value::Map(m) = cur {
            some_cmp_map(
                ev, f, m, ops, parts, &mut pmemo, ovals, nvals, &mut ps, resolved, outers, rows,
            )?
        } else if let Value::Vector(v) = cur {
            some_cmp_vec(
                ev, f, v, ops, parts, &mut pmemo, ovals, nvals, &mut ps, resolved, outers, rows,
            )?
        } else {
            let owned = cur.clone();
            some_cmp_seq(
                ev, f, owned, ops, parts, &mut pmemo, ovals, nvals, &mut ps, resolved, outers, rows,
            )?
        };
        Ok(if found { Value::Bool(true) } else { Value::Nil })
    })
}

/// One some-compare operator name as a comparison kind.
fn cmp_kind(op: &str) -> Option<CmpKind> {
    match op {
        "=" => Some(CmpKind::Eq),
        "not=" => Some(CmpKind::Ne),
        "<" => Some(CmpKind::Lt),
        ">" => Some(CmpKind::Gt),
        "<=" => Some(CmpKind::Lte),
        ">=" => Some(CmpKind::Gte),
        _ => None,
    }
}

/// Resolve `and`/`or` arms, collecting outer reads and nth rows.
fn cmp_resolve_arms(
    arms: &[CmpTest],
    outers: &mut Vec<crate::vm_ops::InPlace>,
    nths: &mut Vec<(crate::vm_ops::InPlace, CmpNthKey)>,
    compiler: &mut Compiler,
) -> Option<Vec<CmpT>> {
    arms.iter()
        .map(|a| cmp_resolve(a, outers, nths, compiler))
        .collect::<Option<Vec<_>>>()
}

/// Resolve a some-compare test, collecting outer reads and nth
/// rows. Returns the test with the row count.
fn cmp_resolve(
    t: &CmpTest,
    outers: &mut Vec<crate::vm_ops::InPlace>,
    nths: &mut Vec<(crate::vm_ops::InPlace, CmpNthKey)>,
    compiler: &mut Compiler,
) -> Option<CmpT> {
    match t {
        CmpTest::And(arms) => Some(CmpT::And(cmp_resolve_arms(arms, outers, nths, compiler)?)),
        CmpTest::Or(arms) => Some(CmpT::Or(cmp_resolve_arms(arms, outers, nths, compiler)?)),
        CmpTest::Not(x) => Some(CmpT::Not(Box::new(cmp_resolve(x, outers, nths, compiler)?))),
        CmpTest::Cmp { op, a, b, .. } => Some(CmpT::Cmp {
            op: cmp_kind(op)?,
            a: cmp_operand_resolve(a, outers, nths, compiler)?,
            b: cmp_operand_resolve(b, outers, nths, compiler)?,
        }),
    }
}

/// A some-compare nth key: an outer read, a literal, or a pure
/// computed form.
enum CmpNthKey {
    Read(crate::vm_ops::InPlace),
    Lit(Value),
    Exec(Operand),
}

/// Resolve one operand, collecting reads and rows.
fn cmp_operand_resolve(
    e: &CmpOperand,
    outers: &mut Vec<crate::vm_ops::InPlace>,
    nths: &mut Vec<(crate::vm_ops::InPlace, CmpNthKey)>,
    compiler: &mut Compiler,
) -> Option<CmpOpnd> {
    match e {
        CmpOperand::Part(i) => Some(CmpOpnd::Part(*i)),
        CmpOperand::Outer(x) => {
            let pos = outers.len();
            outers.push(compiler.in_place(x)?);
            Some(CmpOpnd::Outer(pos))
        }
        CmpOperand::Lit(v) => Some(CmpOpnd::Lit(v.clone())),
        CmpOperand::Nth(v, k) => {
            let vv = compiler.in_place(v)?;
            let kk = match k {
                Expr::Literal(v) => CmpNthKey::Lit(v.clone()),
                Expr::Local(_) => CmpNthKey::Read(compiler.in_place(k)?),
                _ => CmpNthKey::Exec(compiler.operand(k, false)),
            };
            let pos = nths.len();
            nths.push((vv, kk));
            Some(CmpOpnd::Nth(pos))
        }
    }
}

/// One some-compare comparison: `Int`s compare directly, anything
/// else runs the generic equality or ordering.
/// One `cmp_apply` integer comparison, without boxing.
fn cmp_apply_int(op: CmpKind, x: i64, y: i64) -> bool {
    match op {
        CmpKind::Eq => x == y,
        CmpKind::Ne => x != y,
        CmpKind::Lt => x < y,
        CmpKind::Gt => x > y,
        CmpKind::Lte => x <= y,
        CmpKind::Gte => x >= y,
    }
}

fn cmp_apply(
    ev: &mut Evaluator,
    op: CmpKind,
    a: &Value,
    b: &Value,
) -> Result<bool, crate::error::NativeError> {
    use crate::ns::signal_to_native;
    use std::cmp::Ordering;
    if let (Value::Int(x), Value::Int(y)) = (a, b) {
        return Ok(cmp_apply_int(op, *x, *y));
    }
    match op {
        CmpKind::Eq => crate::lazy::equiv_vals(ev, a, b).map_err(signal_to_native),
        CmpKind::Ne => Ok(!crate::lazy::equiv_vals(ev, a, b).map_err(signal_to_native)?),
        CmpKind::Lt => Ok(crate::core::jvm_compare(a, b)? == Ordering::Less),
        CmpKind::Gt => Ok(crate::core::jvm_compare(a, b)? == Ordering::Greater),
        CmpKind::Lte => Ok(matches!(
            crate::core::jvm_compare(a, b)?,
            Ordering::Less | Ordering::Equal
        )),
        CmpKind::Gte => Ok(matches!(
            crate::core::jvm_compare(a, b)?,
            Ordering::Greater | Ordering::Equal
        )),
    }
}

/// One resolved operand's value: parts, outer reads, and
/// literals borrow; `nth` rows read directly.
fn cmp_operand_eval<'a>(
    ev: &mut Evaluator,
    f: &'a Frame<'_>,
    o: &'a CmpOpnd,
    parts: &'a [Value],
    outers: &'a [crate::vm_ops::InPlace],
    nths: &'a [CmpNth],
) -> Result<std::borrow::Cow<'a, Value>, crate::error::NativeError> {
    use std::borrow::Cow;
    match o {
        CmpOpnd::Part(i) => Ok(Cow::Borrowed(&parts[*i])),
        CmpOpnd::Outer(i) => Ok(Cow::Borrowed(outers[*i].get(f))),
        CmpOpnd::Lit(v) => Ok(Cow::Borrowed(v)),
        CmpOpnd::Nth(p) => {
            let row = &nths[*p];
            match row.v {
                Value::Vector(v) => match usize::try_from(row.k).ok().and_then(|i| v.get(i)) {
                    Some(x) => Ok(Cow::Owned(x)),
                    None => Err(crate::error::NativeError::new(
                        ThrowClass::IndexOutOfBoundsException,
                        String::new(),
                    )),
                },
                Value::Str(s) => Ok(Cow::Owned(crate::coll::nth_str(s, row.k, None)?)),
                _ => Ok(Cow::Owned(crate::coll::native_nth(
                    ev,
                    &[row.v.clone(), Value::Int(row.k as i64)],
                )?)),
            }
        }
    }
}

/// Evaluate a resolved test over an entry's parts.
fn cmp_test_eval(
    ev: &mut Evaluator,
    f: &Frame<'_>,
    t: &CmpT,
    parts: &[Value],
    outers: &[crate::vm_ops::InPlace],
    nths: &[CmpNth<'_>],
) -> Result<bool, crate::error::NativeError> {
    match t {
        CmpT::And(arms) => {
            for a in arms {
                if !cmp_test_eval(ev, f, a, parts, outers, nths)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        CmpT::Or(arms) => {
            for a in arms {
                if cmp_test_eval(ev, f, a, parts, outers, nths)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        CmpT::Not(x) => Ok(!cmp_test_eval(ev, f, x, parts, outers, nths)?),
        CmpT::Cmp { op, a, b } => {
            let av = cmp_operand_eval(ev, f, a, parts, outers, nths)?;
            let bv = cmp_operand_eval(ev, f, b, parts, outers, nths)?;
            cmp_apply(ev, *op, &av, &bv)
        }
    }
}

/// One entry on the `Int` road (`None`: not a long-enough
/// vector row, too many parts for the memo, or a needed part
/// is not an `Int` — the caller runs the general road).
fn cmp_entry_static(
    t: &CmpFlat,
    entry: &Value,
    parts: usize,
    memo: &mut [Option<i64>; 8],
    ovals: &[i64],
    nvals: &[i64],
) -> Option<bool> {
    if parts > 8 {
        return None;
    }
    let Value::Vector(v) = entry else {
        return None;
    };
    if v.len() < parts {
        return None;
    }
    memo[..parts].fill(None);
    cmp_flat_eval_static(t, v, memo, ovals, nvals)
}

/// Destructure one some-compare entry into `out`, throwing like
/// the native `nth` chain.
fn cmp_parts(
    ev: &mut Evaluator,
    entry: &Value,
    parts: usize,
    out: &mut Vec<Value>,
) -> Result<(), crate::error::NativeError> {
    out.clear();
    if let Value::Vector(v) = entry {
        for j in 0..parts {
            match v.get(j) {
                Some(x) => out.push(x),
                None => {
                    return Err(crate::error::NativeError::new(
                        ThrowClass::IndexOutOfBoundsException,
                        String::new(),
                    ));
                }
            }
        }
        return Ok(());
    }
    for j in 0..parts {
        out.push(crate::coll::native_nth(
            ev,
            &[entry.clone(), Value::Int(j as i64)],
        )?);
    }
    Ok(())
}

/// A BFS loop (see `try_bfs_loop`), with the queue at lexical
/// index `q`. Every direct call in the shape joins `sites`, so a
/// rebound core op falls back.
/// A level-order queue loop's matched parts (see [`try_ts_level`]).
pub(crate) struct TsLevel<'e> {
    pub(crate) q_init: &'e Expr,
    pub(crate) acc_init: &'e Expr,
    pub(crate) tomb: Value,
    sites: Vec<Arc<DirectCall>>,
}

/// Match `(loop [q Q acc A] (if (empty? q) acc (let [u (peek q)]
/// (if (nil? u) (recur (pop q) (conj acc TOMB)) (recur (conj
/// (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0))))))))`
/// with `q`/`acc`/`u` consecutive at `base` (every direct call
/// joins `sites`, so a rebound core op falls back).
pub(crate) fn ts_shape<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    base: usize,
) -> Option<TsLevel<'e>> {
    inits_below(bindings, base)?;
    let mut sites: Vec<Arc<DirectCall>> = Vec::new();
    let head = ts_head(bindings, body, base, &mut sites)?;
    let inner = ts_peek(head.inner, base, &mut sites)?;
    let (drop, node) = ts_nil(inner, base, &mut sites)?;
    let tomb = ts_drop(drop, base, &mut sites)?;
    ts_node(node, base, &mut sites)?;
    Some(TsLevel {
        q_init: head.q_init,
        acc_init: head.acc_init,
        tomb,
        sites,
    })
}

/// A level-order loop's head: the two plain bindings plus the
/// `(empty? q)` exit to `acc`.
struct TsHead<'e> {
    q_init: &'e Expr,
    acc_init: &'e Expr,
    inner: &'e Expr,
}

fn ts_head<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    base: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<TsHead<'e>> {
    let [(qp, q_init), (ap, acc_init)] = bindings else {
        return None;
    };
    if !matches!(qp, Pattern::Symbol(_)) || !matches!(ap, Pattern::Symbol(_)) {
        return None;
    }
    let [ife] = body else {
        return None;
    };
    let Expr::If { test, then, els } = ife else {
        return None;
    };
    let empty = core_call(test, "empty?", 1)?;
    sites.push(site_of(empty));
    // `core_call` pinned one arg.
    let q_e = &empty.args[0];
    if fill_local(q_e)? != base || fill_local(then)? != base + 1 {
        return None;
    }
    Some(TsHead {
        q_init,
        acc_init,
        inner: els,
    })
}

/// The peek let: `(let [u (peek q)] ?)`.
fn ts_peek<'e>(inner: &'e Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<&'e Expr> {
    let Expr::Let { bindings, body } = inner else {
        return None;
    };
    let [(up, peek_e)] = bindings.as_slice() else {
        return None;
    };
    if !matches!(up, Pattern::Symbol(_)) {
        return None;
    }
    let peek = core_call(peek_e, "peek", 1)?;
    sites.push(site_of(peek));
    // `core_call` pinned one arg.
    let q_e = &peek.args[0];
    if fill_local(q_e)? != base {
        return None;
    }
    let [ife] = body.as_slice() else {
        return None;
    };
    Some(ife)
}

/// The `(nil? u)` split into the drop and node recurs.
fn ts_nil<'e>(
    ife: &'e Expr,
    base: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<(&'e Expr, &'e Expr)> {
    let Expr::If { test, then, els } = ife else {
        return None;
    };
    let nilp = core_call(test, "nil?", 1)?;
    sites.push(site_of(nilp));
    // `core_call` pinned one arg.
    let u_e = &nilp.args[0];
    if fill_local(u_e)? != base + 2 {
        return None;
    }
    Some((then, els))
}

/// The nil arm: `(recur (pop q) (conj acc TOMB))` (binds the
/// tombstone literal).
fn ts_drop(drop: &Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<Value> {
    let Expr::Recur(args) = drop else {
        return None;
    };
    // Two args: the recur targets this loop, and anything else is
    // an analyze-time arity error, never a shape.
    let (pop_e, conj_e) = (&args[0], &args[1]);
    let pop = core_call(pop_e, "pop", 1)?;
    sites.push(site_of(pop));
    // `core_call` pinned one arg.
    let q_e = &pop.args[0];
    if fill_local(q_e)? != base {
        return None;
    }
    let conj = core_call(conj_e, "conj", 2)?;
    sites.push(site_of(conj));
    // `core_call` pinned two args.
    let (acc_e, tomb_e) = (&conj.args[0], &conj.args[1]);
    if fill_local(acc_e)? != base + 1 {
        return None;
    }
    let Expr::Literal(tomb) = tomb_e else {
        return None;
    };
    Some(tomb.clone())
}

/// The node arm: `(recur (conj (pop q) (nth u 1) (nth u 2))
/// (conj acc (str (nth u 0))))`.
fn ts_node(node: &Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<()> {
    let Expr::Recur(args) = node else {
        return None;
    };
    // Two args: the recur targets this loop, and anything else is
    // an analyze-time arity error, never a shape.
    let (q_e, acc_e) = (&args[0], &args[1]);
    ts_queue_step(q_e, base, sites)?;
    let conj = core_call(acc_e, "conj", 2)?;
    sites.push(site_of(conj));
    // `core_call` pinned two args.
    let (acc_e, str_e) = (&conj.args[0], &conj.args[1]);
    if fill_local(acc_e)? != base + 1 {
        return None;
    }
    let str = core_call(str_e, "str", 1)?;
    sites.push(site_of(str));
    // `core_call` pinned one arg.
    let nth_e = &str.args[0];
    ts_nth(nth_e, base, 0, sites)
}

/// The node arm's `(conj (pop q) (nth u 1) (nth u 2))` queue step.
fn ts_queue_step(q_e: &Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<()> {
    let conj = core_call(q_e, "conj", 3)?;
    sites.push(site_of(conj));
    // `core_call` pinned three args.
    let (pop_e, l_e, r_e) = (&conj.args[0], &conj.args[1], &conj.args[2]);
    let pop = core_call(pop_e, "pop", 1)?;
    sites.push(site_of(pop));
    // `core_call` pinned one arg.
    let q_e = &pop.args[0];
    if fill_local(q_e)? != base {
        return None;
    }
    ts_nth(l_e, base, 1, sites)?;
    ts_nth(r_e, base, 2, sites)
}

/// An `(nth u IDX)` child/value read.
fn ts_nth(nth_e: &Expr, base: usize, idx: i64, sites: &mut Vec<Arc<DirectCall>>) -> Option<()> {
    let nth = core_call(nth_e, "nth", 2)?;
    sites.push(site_of(nth));
    // `core_call` pinned two args.
    let (u_e, idx_e) = (&nth.args[0], &nth.args[1]);
    if fill_local(u_e)? != base + 2 {
        return None;
    }
    if matches!(idx_e, Expr::Literal(Value::Int(n)) if *n == idx) {
        Some(())
    } else {
        None
    }
}

/// A preorder tree build's matched parts (see [`ts_build_shape`]).
pub(crate) struct TsBuild {
    sites: Vec<Arc<DirectCall>>,
    pub(crate) self_var: Var,
    static_var: Var,
    /// The null token the source compares each token against.
    pub(crate) null_tok: Arc<str>,
}

/// Match `(fn [toks pos] (if (= (nth toks pos) NULL) [nil (inc
/// pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (SELF
/// toks (inc pos)) [r p2] (SELF toks p1)] [[v l r] p2])))` with
/// the params at `base` (every direct call joins `sites`, so a
/// rebound core op falls back; the two self-calls name one var).
pub(crate) fn ts_build_shape(arity: &Arity, base: usize) -> Option<TsBuild> {
    if arity.rest.is_some() {
        return None;
    }
    if arity.fixed.len() != 2 || !arity.fixed.iter().all(|p| matches!(p, Pattern::Symbol(_))) {
        return None;
    }
    let [body] = arity.body.as_slice() else {
        return None;
    };
    let Expr::If { test, then, els } = body else {
        return None;
    };
    let mut sites: Vec<Arc<DirectCall>> = Vec::new();
    let null_tok = ts_build_null(test, then, base, &mut sites)?;
    let (self_var, static_var) = ts_build_node(els, base, &mut sites)?;
    Some(TsBuild {
        sites,
        self_var,
        static_var,
        null_tok,
    })
}

/// The null arm: `(= (nth toks pos) NULL)`, NULL any string
/// literal (the answered token), plus `[nil (inc pos)]`.
fn ts_build_null(
    test: &Expr,
    then: &Expr,
    base: usize,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<Arc<str>> {
    let eq = core_call(test, "=", 2)?;
    sites.push(site_of(eq));
    // `core_call` pinned two args.
    let (nth_e, hash_e) = (&eq.args[0], &eq.args[1]);
    ts_build_nth(nth_e, base, sites)?;
    let Expr::Literal(Value::Str(null_tok)) = hash_e else {
        return None;
    };
    let Expr::VecLit(pair, None) = then else {
        return None;
    };
    let [nil_e, inc_e] = pair.as_slice() else {
        return None;
    };
    if !matches!(nil_e, Expr::Literal(Value::Nil)) {
        return None;
    }
    let inc = core_call(inc_e, "inc", 1)?;
    sites.push(site_of(inc));
    // `core_call` pinned one arg.
    let pos_e = &inc.args[0];
    if fill_local(pos_e)? != base + 1 {
        return None;
    }
    Some(Arc::clone(null_tok))
}

/// An `(nth toks pos)` token read.
fn ts_build_nth(nth_e: &Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<()> {
    let nth = core_call(nth_e, "nth", 2)?;
    sites.push(site_of(nth));
    // `core_call` pinned two args.
    let (toks_e, pos_e) = (&nth.args[0], &nth.args[1]);
    if fill_local(toks_e)? != base || fill_local(pos_e)? != base + 1 {
        return None;
    }
    Some(())
}

/// The node arm: the parse plus the two self-calls (binds the
/// self var and the static head var).
fn ts_build_node(els: &Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<(Var, Var)> {
    let Expr::Let { bindings, body } = els else {
        return None;
    };
    let [(vp, parse_e), (lp, left_e), (rp, right_e)] = bindings.as_slice() else {
        return None;
    };
    if !matches!(vp, Pattern::Symbol(_)) {
        return None;
    }
    redgw_pair(lp)?;
    redgw_pair(rp)?;
    let static_var = ts_build_parse(parse_e, base, sites)?;
    let self_var = ts_build_left(left_e, base, sites)?;
    ts_build_right(right_e, base, &self_var, sites)?;
    let [ret] = body.as_slice() else {
        return None;
    };
    let Expr::VecLit(pair, None) = ret else {
        return None;
    };
    let [node_e, p2_e] = pair.as_slice() else {
        return None;
    };
    let Expr::VecLit(node, None) = node_e else {
        return None;
    };
    let [v_e, l_e, r_e] = node.as_slice() else {
        return None;
    };
    if fill_local(v_e)? != base + 2
        || fill_local(l_e)? != base + 3
        || fill_local(r_e)? != base + 5
        || fill_local(p2_e)? != base + 6
    {
        return None;
    }
    Some((self_var, static_var))
}

/// The `(Long/parseLong (nth toks pos))` value (binds the static
/// head var).
fn ts_build_parse(parse_e: &Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<Var> {
    let Expr::Invoke { head, args, .. } = parse_e else {
        return None;
    };
    let Expr::Global(var) = head.as_ref() else {
        return None;
    };
    if var.sym.namespace() != Some("clojure.core") || var.sym.name() != "__static*" {
        return None;
    }
    let [class_e, member_e, nth_e] = args.as_slice() else {
        return None;
    };
    // The quotes always hold strings (see `static_call`):
    // anything else fails the class check like a foreign static.
    let (class, member) = (str_const(class_e), str_const(member_e));
    if class.as_deref() != Some("java.lang.Long") || member.as_deref() != Some("parseLong") {
        return None;
    }
    ts_build_nth(nth_e, base, sites)?;
    Some(var.clone())
}

/// The left self-call: `(SELF toks (inc pos))` (binds SELF).
fn ts_build_left(left_e: &Expr, base: usize, sites: &mut Vec<Arc<DirectCall>>) -> Option<Var> {
    let Expr::Invoke { head, args, .. } = left_e else {
        return None;
    };
    let Expr::Global(var) = head.as_ref() else {
        return None;
    };
    let [toks_e, inc_e] = args.as_slice() else {
        return None;
    };
    if fill_local(toks_e)? != base {
        return None;
    }
    let inc = core_call(inc_e, "inc", 1)?;
    sites.push(site_of(inc));
    // `core_call` pinned one arg.
    let pos_e = &inc.args[0];
    if fill_local(pos_e)? != base + 1 {
        return None;
    }
    Some(var.clone())
}

/// The right self-call: `(SELF toks p1)` over the same var.
fn ts_build_right(
    right_e: &Expr,
    base: usize,
    self_var: &Var,
    sites: &mut Vec<Arc<DirectCall>>,
) -> Option<()> {
    let _ = sites;
    let Expr::Invoke { head, args, .. } = right_e else {
        return None;
    };
    let Expr::Global(var) = head.as_ref() else {
        return None;
    };
    if var.id != self_var.id {
        return None;
    }
    let [toks_e, p1_e] = args.as_slice() else {
        return None;
    };
    if fill_local(toks_e)? != base || fill_local(p1_e)? != base + 4 {
        return None;
    }
    Some(())
}

pub(crate) fn bfs_shape<'e>(
    bindings: &'e [(Pattern, Expr)],
    body: &'e [Expr],
    q: usize,
) -> Option<Bfs<'e>> {
    inits_below(bindings, q)?;
    let mut sites: Vec<Arc<DirectCall>> = Vec::new();
    let head = bfs_head(bindings, body, q, &mut sites)?;
    let adj = step_adj(head.red, head.q, head.d, head.u, &mut sites)?;
    if fill_local(adj)? >= q {
        return None;
    }
    Some(Bfs {
        q_init: head.q_init,
        d_init: head.d_init,
        adj,
        sites,
    })
}

/// Evaluate a `recur`'s operands (in order) and write the target
/// registers only after every operand has evaluated — the same
/// order `recur1..4`/`recur_n` keep.
fn write_recur_ops(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    t: &[usize],
    ops: &[Operand],
) -> Result<(), Signal> {
    match ops {
        [a] => write_ops1(ev, f, t, a),
        [a, b] => write_ops2(ev, f, t, a, b),
        [a, b, c] => write_ops3(ev, f, t, a, b, c),
        [a, b, c, d] => write_ops4(ev, f, t, a, b, c, d),
        ops => write_ops_n(ev, f, t, ops),
    }
}

fn write_ops1(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    t: &[usize],
    a: &Operand,
) -> Result<(), Signal> {
    let v = a.eval(ev, f)?;
    set_reg(&mut f.regs[t[0]], v);
    Ok(())
}

fn write_ops2(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    t: &[usize],
    a: &Operand,
    b: &Operand,
) -> Result<(), Signal> {
    let (va, vb) = (a.eval(ev, f)?, b.eval(ev, f)?);
    set_reg(&mut f.regs[t[0]], va);
    set_reg(&mut f.regs[t[1]], vb);
    Ok(())
}

fn write_ops3(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    t: &[usize],
    a: &Operand,
    b: &Operand,
    c: &Operand,
) -> Result<(), Signal> {
    let (va, vb, vc) = (a.eval(ev, f)?, b.eval(ev, f)?, c.eval(ev, f)?);
    set_reg(&mut f.regs[t[0]], va);
    set_reg(&mut f.regs[t[1]], vb);
    set_reg(&mut f.regs[t[2]], vc);
    Ok(())
}

fn write_ops4(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    t: &[usize],
    a: &Operand,
    b: &Operand,
    c: &Operand,
    d: &Operand,
) -> Result<(), Signal> {
    let (va, vb, vc, vd) = (
        a.eval(ev, f)?,
        b.eval(ev, f)?,
        c.eval(ev, f)?,
        d.eval(ev, f)?,
    );
    set_reg(&mut f.regs[t[0]], va);
    set_reg(&mut f.regs[t[1]], vb);
    set_reg(&mut f.regs[t[2]], vc);
    set_reg(&mut f.regs[t[3]], vd);
    Ok(())
}

fn write_ops_n(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    t: &[usize],
    ops: &[Operand],
) -> Result<(), Signal> {
    let mut values: SmallVec<[Value; 8]> = SmallVec::new();
    for op in ops {
        values.push(op.eval(ev, f)?);
    }
    for (r, v) in t.iter().zip(values) {
        set_reg(&mut f.regs[*r], v);
    }
    Ok(())
}

/// Run a fused loop body in one Rust loop (no `Recur` signal
/// per iteration): `fused_once`'s `None` continues, its value
/// ends the loop, and a `Recur` signal from an opaque leaf is
/// absorbed like [`run_loop`]'s.
fn run_fused<const TICK: bool>(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    fused: &FusedLoop,
    fuel: &mut u32,
) -> Result<Value, Signal> {
    loop {
        match fused_once(ev, f, code, fused) {
            Ok(Some(v)) => return Ok(v),
            // A plain `recur` (no unpacks: a ticking loop binds symbols).
            Ok(None) if TICK => match tick(ev, f, code, fuel) {
                Turn::Go => {}
                Turn::Done(v) => return Ok(v),
                Turn::Cool => return run_fused::<false>(ev, f, code, fused, fuel),
            },
            Ok(None) => {}
            Err(Signal::Recur(values)) => absorb_recur_values(code, f, values),
            Err(s) => return Err(s),
        }
        run_unpacks(ev, f, code)?;
    }
}

/// One fused iteration: the exit branch's value, or `None` after
/// a `recur` wrote the target registers.
fn fused_once(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    fused: &FusedLoop,
) -> Result<Option<Value>, Signal> {
    if (fused.test)(ev, f)? != fused.recur_when_true {
        return (fused.exit)(ev, f).map(Some);
    }
    write_recur_ops(ev, f, &code.targets, &fused.ops)?;
    Ok(None)
}

/// An unboxed source's value (`None` for a non-`Int` read: the
/// stretch deopts).
#[inline(always)]
fn int_src_value(src: &IntSrc, f: &Frame<'_>, state: &[i64]) -> Option<i64> {
    let v = match src {
        IntSrc::State(p) => return Some(state[*p]),
        IntSrc::Reg(r) => &f.regs[*r],
        IntSrc::Up(u) => &f.up[*u],
        IntSrc::Kst(n) => return Some(*n),
    };
    match v {
        Value::Int(n) => Some(*n),
        _ => None,
    }
}

/// The unboxed test's verdict (`None` deopts).
#[inline(always)]
fn int_test_value(test: &IntTest, f: &Frame<'_>, state: &[i64]) -> Option<bool> {
    match test {
        IntTest::One(op, a) => Some(op.test(int_src_value(a, f, state)?)),
        IntTest::Two(op, a, b) => {
            Some(op.test(int_src_value(a, f, state)?, int_src_value(b, f, state)?))
        }
    }
}

/// The next unboxed state (every operand read from the current
/// state first, like the boxed write-after-all; `next` is
/// pre-sized to the state; `false` deopts).
#[inline(always)]
fn int_next_state(int: &IntFused, f: &Frame<'_>, state: &[i64], next: &mut [i64]) -> bool {
    for (slot, op) in next.iter_mut().zip(&int.ops) {
        let v = match op {
            IntOperand::Src(a) => int_src_value(a, f, state),
            IntOperand::One(op, a) => int_src_value(a, f, state).and_then(|x| op.apply(x)),
            IntOperand::Two(op, a, b) => {
                match (int_src_value(a, f, state), int_src_value(b, f, state)) {
                    (Some(x), Some(y)) => op.apply(x, y),
                    _ => None,
                }
            }
        };
        match v {
            Some(v) => *slot = v,
            None => return false,
        }
    }
    true
}

/// Whether every site of the program still validates, checking
/// under a fresh snapshot (the sentinel start forces the first
/// stretch's validation through here).
#[inline(always)]
fn int_sites_ok(ev: &mut Evaluator, int: &IntFused, snap: &mut (u64, u64)) -> bool {
    if ev.direct_snapshot() == *snap {
        return true;
    }
    let ok = sites_ok(&int.sites, ev);
    *snap = ev.direct_snapshot();
    ok
}

/// The unboxed stretch of a fused loop (see [`IntFused`]): runs
/// plain iterations on `i64` locals and deopts to [`run_fused`]
/// with the state written back at the first miss or exit. The
/// iteration that deopts has run nothing observable (the test
/// and operands are pure int reads), so the boxed road re-runs
/// it whole.
fn run_fused_int(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    code: &LoopCode,
    fused: &FusedLoop,
    int: &IntFused,
) -> Result<Value, Signal> {
    // No scalar program to hand over to (see `run_loop`).
    let mut fuel = u32::MAX;
    let mut cur_buf: SmallVec<[i64; 8]> = SmallVec::new();
    for r in code.targets.iter() {
        match f.regs[*r] {
            Value::Int(n) => cur_buf.push(n),
            _ => return run_fused::<false>(ev, f, code, fused, &mut fuel),
        }
    }
    let mut snap = (u64::MAX, u64::MAX);
    let mut nxt_buf: SmallVec<[i64; 8]> = SmallVec::new();
    nxt_buf.resize(cur_buf.len(), 0);
    // Ping-pong the two buffers (a per-iteration copy of the
    // state would dominate the stretch it saves).
    let mut flipped = false;
    loop {
        let (state, next): (&[i64], &mut [i64]) = if flipped {
            (&nxt_buf, &mut cur_buf)
        } else {
            (&cur_buf, &mut nxt_buf)
        };
        if !int_sites_ok(ev, int, &mut snap) {
            break;
        }
        match int_test_value(&int.test, f, state) {
            Some(t) if t == fused.recur_when_true => {}
            _ => break,
        }
        if !int_next_state(int, f, state, next) {
            break;
        }
        flipped = !flipped;
    }
    let state: &[i64] = if flipped { &nxt_buf } else { &cur_buf };
    for (r, v) in code.targets.iter().zip(state) {
        set_reg(&mut f.regs[*r], Value::Int(*v));
    }
    run_fused::<false>(ev, f, code, fused, &mut fuel)
}

/// A tree-evaluator frame holding `locs`' values at their lexical
/// indexes.
fn frame_env(f: &Frame<'_>, locs: &[Loc]) -> Env {
    if locs.is_empty() {
        Env::new()
    } else {
        Env::new().extend(locs.iter().map(|l| f.get(*l).clone()).collect())
    }
}

/// `case*`'s dispatch shape.
struct CaseShape {
    shift: i32,
    mask: i32,
    skip: Vec<i32>,
    test: CaseTest,
}

/// A constant-message throwable (a fresh identity per evaluation).
fn new_throwable(ev: &mut Evaluator, class: ThrowClass, message: &Arc<str>) -> Value {
    Value::Throwable(Arc::new(Throwable {
        id: ev.next_id(),
        class,
        message: Some(Arc::clone(message)),
        data: None,
        cause: None,
    }))
}

/// Clone with the scalar kinds inline (no call into the clone glue).
#[inline(always)]
pub(crate) fn clone_value(v: &Value) -> Value {
    match v {
        Value::Int(n) => Value::Int(*n),
        Value::Nil => Value::Nil,
        Value::Bool(b) => Value::Bool(*b),
        other => other.clone(),
    }
}

/// Overwrite a register, skipping the drop glue for scalars.
#[inline(always)]
fn set_reg(slot: &mut Value, v: Value) {
    let old = std::mem::replace(slot, v);
    if matches!(
        old,
        Value::Int(_) | Value::Nil | Value::Bool(_) | Value::Char(_) | Value::Double(_)
    ) {
        std::mem::forget(old);
    }
}

fn konst(v: Value) -> Exec {
    Box::new(move |_, _| Ok(v.clone()))
}

/// A last-use read: the value moves out (the register is dead).
fn take_local(r: usize) -> Exec {
    Box::new(move |_, f| Ok(std::mem::replace(&mut f.regs[r], Value::Nil)))
}

pub(crate) fn local(loc: Loc) -> Exec {
    match loc {
        Loc::Reg(r) => Box::new(move |_, f| Ok(clone_value(&f.regs[r]))),
        Loc::Up(u) => Box::new(move |_, f| Ok(f.up[u].clone())),
        Loc::Rec(j) => Box::new(move |_, f| Ok(f.rec[j].clone())),
    }
}

/// The next VM cache site (process-wide numbering: every
/// evaluator indexes its own cache by it).
pub(crate) fn next_site() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn global(var: Var) -> Exec {
    let site = next_site();
    Box::new(move |ev, _| Ok(ev.site_global(site, &var)))
}

/// A direct-call argument: literals and locals read in place (no
/// clone for the `Int` fast paths).
pub(crate) enum Operand {
    Const(Value),
    /// A local; `true` marks a last-use register read, which moves
    /// out on evaluation.
    Loc(Loc, bool),
    Exec(Exec),
}

impl Operand {
    /// A computed operand's value (`None` for in-place operands).
    pub(crate) fn computed(
        &self,
        ev: &mut Evaluator,
        f: &mut Frame<'_>,
    ) -> Result<Option<Value>, Signal> {
        match self {
            Operand::Exec(e) => e(ev, f).map(Some),
            _ => Ok(None),
        }
    }

    /// The operand in place (`computed` holds an `Exec`'s value).
    pub(crate) fn read<'v>(&'v self, f: &'v Frame<'_>, computed: Option<&'v Value>) -> &'v Value {
        match self {
            Operand::Const(v) => v,
            Operand::Loc(l, _) => f.get(*l),
            Operand::Exec(_) => computed.expect("computed operands are evaluated first"),
        }
    }

    #[inline]
    pub(crate) fn eval(&self, ev: &mut Evaluator, f: &mut Frame<'_>) -> Result<Value, Signal> {
        match self {
            Operand::Const(v) => Ok(v.clone()),
            Operand::Loc(Loc::Reg(r), true) => Ok(std::mem::replace(&mut f.regs[*r], Value::Nil)),
            Operand::Loc(l, _) => Ok(clone_value(f.get(*l))),
            Operand::Exec(e) => e(ev, f),
        }
    }
}

fn eval_operands(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    ops: &[Operand],
    out: &mut SmallVec<[Value; 4]>,
) -> Result<(), Signal> {
    for op in ops {
        out.push(op.eval(ev, f)?);
    }
    Ok(())
}

/// The slow road (validation miss): re-resolve the head and invoke
/// generally, like the tree evaluator's `invoke_direct_slow`.
fn direct_slow(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    site: &DirectCall,
    ops: &[Operand],
) -> Result<Value, Signal> {
    let callee = ev.deref_var_cached(site.var.id, &site.var.sym);
    let mut values: SmallVec<[Value; 4]> = SmallVec::new();
    eval_operands(ev, f, ops, &mut values)?;
    call_value(ev, &callee, &mut values, site.span)
}

/// Finish a declined fused call over inputs it already evaluated:
/// the leading `pre` args (fn literals the kernel never needed)
/// evaluate now, then the call's var runs over them plus `rest`.
/// Re-running the plain call instead would evaluate the inputs
/// twice — or read a moved last-use local as nil.
fn call_seeded(
    ev: &mut Evaluator,
    f: &mut Frame<'_>,
    site: &DirectCall,
    pre: &[Operand],
    rest: impl IntoIterator<Item = Value>,
) -> Result<Value, Signal> {
    let mut values: SmallVec<[Value; 4]> = SmallVec::new();
    eval_operands(ev, f, pre, &mut values)?;
    values.extend(rest);
    let callee = ev.deref_var_cached(site.var.id, &site.var.sym);
    call_value(ev, &callee, &mut values, site.span)
}

fn direct_general(site: Arc<DirectCall>, ops: Vec<Operand>) -> Exec {
    let sid = next_site();
    Box::new(move |ev, f| {
        if !ev.site_direct_valid(sid, &site) {
            return direct_slow(ev, f, &site, &ops);
        }
        let mut values: SmallVec<[Value; 4]> = SmallVec::new();
        eval_operands(ev, f, &ops, &mut values)?;
        ev.call_direct_values(&site, &mut values)
    })
}

/// The direct call `e` makes to `clojure.core/<name>` with `argc`
/// arguments.
/// An `if`'s test and branches (`None` for any other form).
fn if_parts(e: &Expr) -> Option<(&Expr, &Expr, &Expr)> {
    let Expr::If { test, then, els } = e else {
        return None;
    };
    Some((test, then, els))
}

/// A `recur`'s args as an array of its arity (`None` for any
/// other form or arity).
fn recur_args<const N: usize>(e: &Expr) -> Option<&[Expr; N]> {
    let Expr::Recur(args) = e else {
        return None;
    };
    args.as_slice().try_into().ok()
}

/// A call's args as an array of its arity (`None` for another
/// arity).
fn call_args<const N: usize>(call: &DirectCall) -> Option<&[Expr; N]> {
    call.args.as_slice().try_into().ok()
}

fn core_call<'e>(e: &'e Expr, name: &str, argc: usize) -> Option<&'e DirectCall> {
    match e {
        Expr::DirectNative(call)
            if call.args.len() == argc && crate::vm_ops::core_name(call) == Some(name) =>
        {
            Some(call)
        }
        _ => None,
    }
}

fn vector_int_len(value: &Value) -> Option<usize> {
    match value {
        Value::Vector(vector) => Some(vector.len()),
        Value::Extension(ext) => ext
            .as_any()
            .downcast_ref::<clj_value::SubVectorValue>()
            .map(clj_value::SubVectorValue::len),
        _ => None,
    }
}

fn vector_int_at(value: &Value, index: usize) -> Option<i64> {
    match value {
        Value::Vector(vector) => vector.get_int(index),
        Value::Extension(ext) => {
            let subvec = ext.as_any().downcast_ref::<clj_value::SubVectorValue>()?;
            if index < subvec.len() {
                subvec.vec().get_int(subvec.start().checked_add(index)?)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn vector_nth_peek_gt_fast(target: &Value, stack: &Value, rhs: &Value) -> Option<bool> {
    let Value::Int(rhs) = rhs else {
        return None;
    };
    let last = vector_int_len(stack)?.checked_sub(1)?;
    let index = vector_int_at(stack, last)?;
    if !(0..=i32::MAX as i64).contains(&index) {
        return None;
    }
    vector_int_at(target, index as usize).map(|lhs| lhs > *rhs)
}

fn compare_pos_call(call: &DirectCall) -> Option<&DirectCall> {
    if crate::vm_ops::core_name(call) != Some("pos?") {
        return None;
    }
    let [Expr::DirectNative(compare)] = call.args.as_slice() else {
        return None;
    };
    (crate::vm_ops::core_name(compare) == Some("compare")).then_some(compare)
}

enum CompareRead {
    Value(crate::vm_ops::InPlace),
    Nth(crate::vm_ops::InPlace, crate::vm_ops::InPlace),
}

fn compare_nth_index(value: &Value) -> Option<usize> {
    match value {
        Value::Int(index) if (0..=i32::MAX as i64).contains(index) => Some(*index as usize),
        _ => None,
    }
}

/// Compare in-place operands, borrowing vector items for `nth` reads.
/// `None` declines shapes whose ordinary `nth` path may differ (for
/// example a non-vector source or an invalid index).
fn compare_reads(
    left: &CompareRead,
    right: &CompareRead,
    frame: &Frame<'_>,
) -> Option<Result<std::cmp::Ordering, NativeError>> {
    use CompareRead::{Nth, Value as Direct};
    match (left, right) {
        (Direct(left), Direct(right)) => {
            Some(crate::core::jvm_compare(left.get(frame), right.get(frame)))
        }
        (Nth(coll, index), Direct(right)) => {
            let Value::Vector(vector) = coll.get(frame) else {
                return None;
            };
            let index = compare_nth_index(index.get(frame))?;
            vector.read_at(index, |left| {
                Some(crate::core::jvm_compare(left, right.get(frame)))
            })
        }
        (Direct(left), Nth(coll, index)) => {
            let Value::Vector(vector) = coll.get(frame) else {
                return None;
            };
            let index = compare_nth_index(index.get(frame))?;
            vector.read_at(index, |right| {
                Some(crate::core::jvm_compare(left.get(frame), right))
            })
        }
        (Nth(left_coll, left_index), Nth(right_coll, right_index)) => {
            let Value::Vector(left_vector) = left_coll.get(frame) else {
                return None;
            };
            let Value::Vector(right_vector) = right_coll.get(frame) else {
                return None;
            };
            let left_index = compare_nth_index(left_index.get(frame))?;
            let right_index = compare_nth_index(right_index.get(frame))?;
            left_vector.read_at(left_index, |left| {
                right_vector.read_at(right_index, |right| {
                    Some(crate::core::jvm_compare(left, right))
                })
            })
        }
    }
}

fn deque_method_shape<'a>(
    head: &'a Expr,
    args: &'a [Expr],
) -> Option<(
    &'a Var,
    crate::emucoll::DequeMember,
    &'a Expr,
    Option<&'a Expr>,
)> {
    let Expr::Global(var) = head else {
        return None;
    };
    if var.sym.namespace() != Some("clojure.core") || var.sym.name() != "__meth*" {
        return None;
    }
    let [
        Expr::Quote(Value::Str(name)) | Expr::Literal(Value::Str(name)),
        receiver,
        rest @ ..,
    ] = args
    else {
        return None;
    };
    let member = crate::emucoll::DequeMember::from_name(name, rest.len())?;
    Some((var, member, receiver, rest.first()))
}

fn is_method_dispatch(eval: &mut Evaluator, var: &Var) -> bool {
    let root = eval.deref_var_cached(var.id, &var.sym);
    crate::ext::as_native(&root).is_some_and(|native| {
        matches!(native.func, crate::ext::NativeTarget::Ptr(f)
            if std::ptr::fn_addr_eq(f, crate::types::native_meth as crate::ns::NativeFnPtr))
    })
}

/// A suffix trim expressed as two reversals. The callable and input
/// reads must leave the four native sites' evaluation order intact.
pub(crate) fn trim_vector_tail_shape(
    call: &DirectCall,
) -> Option<(&Expr, &Expr, [&DirectCall; 4])> {
    let ([arg], Some("vec")) = (call.args.as_slice(), crate::vm_ops::core_name(call)) else {
        return None;
    };
    let outer = core_call(arg, "reverse", 1)?;
    let drop = core_call(&outer.args[0], "drop-while", 2)?;
    let inner = core_call(&drop.args[1], "reverse", 1)?;
    let predicate = &drop.args[0];
    let input = &inner.args[0];
    (matches!(predicate, Expr::Local(_) | Expr::Literal(_) | Expr::Fn(_))
        && matches!(input, Expr::Local(_) | Expr::Literal(_)))
    .then_some((predicate, input, [call, outer, drop, inner]))
}

/// `(assoc! t k (conj (nth t k) x))`'s parts: the transient local,
/// the key, the appended form, and the `conj` and `nth` calls.
type AssocConj<'e> = (&'e Expr, &'e Expr, &'e Expr, &'e DirectCall, &'e DirectCall);

/// The fused transient update's shape (see
/// `Compiler::try_assoc_conj`): one local `t` and the same key (a
/// local or `Int` literal) in both places.
fn assoc_conj_shape(call: &DirectCall) -> Option<AssocConj<'_>> {
    let ([t, k, upd], Some("assoc!")) = (&call.args[..], crate::vm_ops::core_name(call)) else {
        return None;
    };
    let conj = core_call(upd, "conj", 2)?;
    let nth = core_call(&conj.args[0], "nth", 2)?;
    let same_t = matches!((t, &nth.args[0]), (Expr::Local(a), Expr::Local(b)) if a == b);
    let same_k = match (k, &nth.args[1]) {
        (Expr::Local(a), Expr::Local(b)) => a == b,
        (Expr::Literal(Value::Int(a)), Expr::Literal(Value::Int(b))) => a == b,
        _ => false,
    };
    (same_t && same_k).then_some((t, k, &conj.args[1], conj, nth))
}

/// `(conj (disj h k) v)`'s parts: the inner `disj` call and the
/// set, key, and value forms (`None` for any other shape).
pub(crate) fn conj_disj_shape(call: &DirectCall) -> Option<(&DirectCall, &Expr, &Expr, &Expr)> {
    let ([inner, v], Some("conj")) = (&call.args[..], crate::vm_ops::core_name(call)) else {
        return None;
    };
    let Expr::DirectNative(disj) = inner else {
        return None;
    };
    let ([h, k], Some("disj")) = (&disj.args[..], crate::vm_ops::core_name(disj)) else {
        return None;
    };
    Some((disj, h, k, v))
}

/// Whether the arity is the native static-parser shape (a
/// single `__static*` numeric parse over a symbol param): the
/// native answers those in one Rust loop (see
/// [`crate::classemu::try_mapv_static_parse`]).
fn mapv_static_parse_shape(arity: &Arity) -> bool {
    if !matches!(arity.fixed.as_slice(), [Pattern::Symbol(_)]) {
        return false;
    }
    let [Expr::Invoke { head, args, .. }] = arity.body.as_slice() else {
        return false;
    };
    let Expr::Global(var) = head.as_ref() else {
        return false;
    };
    if var.sym.namespace() != Some("clojure.core") || var.sym.name() != "__static*" {
        return false;
    }
    let [
        Expr::Quote(Value::Str(class)),
        Expr::Quote(Value::Str(method)),
        Expr::Local(_),
    ] = args.as_slice()
    else {
        return false;
    };
    matches!(
        (class.as_ref(), method.as_ref()),
        ("java.lang.Long", "parseLong")
            | ("java.lang.Integer", "parseInt")
            | ("java.lang.Double", "parseDouble")
    )
}

/// Whether a `mapv` fn body inlines into the caller's frame (see
/// `Compiler::try_mapv_inline`): no new numbering (`fn`, `loop`
/// and friends rebind locals the inline scope does not model),
/// no `recur` (it would target the wrong loop) and no `try`
/// (unwinding through the fused loop is untested). Anything
/// unlisted falls back rather than risk a miscompile. Also
/// reports a call anywhere under the body — a general `Invoke`
/// or an analyzer-inlined `InlineCall` (the scalar tier-up
/// signal: only fused callees beat the boxed walk).
fn mapv_inlineable(body: &[Expr], nested: bool) -> (bool, bool) {
    body.iter()
        .map(|e| mapv_inlineable_one(e, nested))
        .fold(ok(), both)
}

/// [`mapv_inlineable`] declining any nested fn (the historical
/// gate for most builders).
fn mapv_inlineable_strict(body: &[Expr]) -> (bool, bool) {
    mapv_inlineable(body, false)
}

/// [`mapv_inlineable`] over bodies with nested fns (each must
/// inline recursively): mapv builders compile nested fusible
/// shapes inline, other nested fns as ordinary closures.
fn mapv_inlineable_nested(body: &[Expr]) -> (bool, bool) {
    mapv_inlineable(body, true)
}

/// Combine two [`mapv_inlineable`] answers.
fn both((a_ok, a_inv): (bool, bool), (b_ok, b_inv): (bool, bool)) -> (bool, bool) {
    (a_ok && b_ok, a_inv || b_inv)
}

/// [`mapv_inlineable`]'s identity.
fn ok() -> (bool, bool) {
    (true, false)
}

/// [`mapv_inlineable_one`] over atoms and fns: `None` for any
/// other form.
fn mapv_inl_atom(e: &Expr, nested: bool) -> Option<(bool, bool)> {
    match e {
        Expr::Recur(_)
        | Expr::Loop { .. }
        | Expr::BoundFn { .. }
        | Expr::LetFn { .. }
        | Expr::Try { .. }
        | Expr::Def { .. }
        | Expr::DefMacro { .. }
        | Expr::Ns { .. }
        | Expr::Declare { .. } => Some((false, false)),
        Expr::Fn(fun) if nested => {
            // A nested fn whose every body inlines (checked
            // recursively, to any depth): the builders compile it
            // inline when its shape fuses, else as an ordinary
            // closure value per item (slower but correct, like an
            // unfused loop). Calls propagate (tiering sees them).
            Some(
                fun.arities
                    .iter()
                    .map(|a| mapv_inlineable(&a.body, true))
                    .fold(ok(), both),
            )
        }
        Expr::Fn(_) => Some((false, false)),
        Expr::Literal(_)
        | Expr::Quote(_)
        | Expr::VarRef(_)
        | Expr::Global(_)
        | Expr::Local(_)
        | Expr::NewThrowable { .. } => Some(ok()),
        _ => None,
    }
}

/// [`mapv_inlineable_one`] over sequencing forms: `None` for any
/// other form.
fn mapv_inl_seq(e: &Expr, nested: bool) -> Option<(bool, bool)> {
    match e {
        Expr::If { test, then, els } => Some(both(
            mapv_inlineable_one(test, nested),
            both(
                mapv_inlineable_one(then, nested),
                mapv_inlineable_one(els, nested),
            ),
        )),
        Expr::Do(body) => Some(mapv_inlineable(body, nested)),
        Expr::Let { bindings, body } => Some(both(
            bindings
                .iter()
                .map(|(_, init)| mapv_inlineable_one(init, nested))
                .fold(ok(), both),
            mapv_inlineable(body, nested),
        )),
        Expr::Throw(inner) => Some(mapv_inlineable_one(inner, nested)),
        Expr::Set { val, .. } => Some(mapv_inlineable_one(val, nested)),
        _ => None,
    }
}

/// [`mapv_inlineable_one`] over binding forms: `None` for any
/// other form.
fn mapv_inl_bind(e: &Expr, nested: bool) -> Option<(bool, bool)> {
    match e {
        Expr::Binding { pairs, body } | Expr::WithRedefs { pairs, body } => Some(both(
            pairs
                .iter()
                .map(|(_, init)| mapv_inlineable_one(init, nested))
                .fold(ok(), both),
            mapv_inlineable(body, nested),
        )),
        Expr::WithBindings { map, body } => Some(both(
            mapv_inlineable_one(map, nested),
            mapv_inlineable(body, nested),
        )),
        Expr::Assert { test, message, .. } => Some(both(
            mapv_inlineable_one(test, nested),
            message
                .as_ref()
                .map(|m| mapv_inlineable_one(m, nested))
                .unwrap_or_else(ok),
        )),
        Expr::Time { expr } => Some(mapv_inlineable_one(expr, nested)),
        Expr::WithOutStr { body, .. } => Some(mapv_inlineable(body, nested)),
        _ => None,
    }
}

/// [`mapv_inlineable_one`] over context forms: `None` for any
/// other form.
fn mapv_inl_ctx(e: &Expr, nested: bool) -> Option<(bool, bool)> {
    match e {
        Expr::WithInStr { s, body, .. } => Some(both(
            mapv_inlineable_one(s, nested),
            mapv_inlineable(body, nested),
        )),
        Expr::LazySeqStar { body } => Some(mapv_inlineable(body, nested)),
        Expr::DelayStar { body, .. } => Some(mapv_inlineable(body, nested)),
        Expr::Locking { lockee, body } => Some(both(
            mapv_inlineable_one(lockee, nested),
            mapv_inlineable(body, nested),
        )),
        Expr::Sync { body } | Expr::Io { body } => Some(mapv_inlineable(body, nested)),
        Expr::CaseStar {
            expr,
            default,
            cases,
            ..
        } => Some(both(
            mapv_inlineable_one(expr, nested),
            both(
                mapv_inlineable_one(default, nested),
                cases
                    .iter()
                    .map(|(_, test, then)| {
                        both(
                            mapv_inlineable_one(test, nested),
                            mapv_inlineable_one(then, nested),
                        )
                    })
                    .fold(ok(), both),
            ),
        )),
        _ => None,
    }
}

/// [`mapv_inlineable_one`] over calls and literals (the remaining
/// forms).
fn mapv_inl_call(e: &Expr, nested: bool) -> (bool, bool) {
    match e {
        Expr::Invoke { head, args, .. } => {
            let (kids_ok, _) = both(
                mapv_inlineable_one(head, nested),
                mapv_inlineable(args, nested),
            );
            (kids_ok, true)
        }
        Expr::DirectNative(call) => mapv_inlineable(&call.args, nested),
        Expr::InlineCall(inner) => {
            let (kids_ok, _) = both(
                mapv_inlineable(&inner.args, nested),
                mapv_inlineable(&inner.body, nested),
            );
            (kids_ok, true)
        }
        Expr::VecLit(items, _) => mapv_inlineable(items, nested),
        Expr::SetLit(items, _) => mapv_inlineable(items, nested),
        Expr::MapLit(pairs, _) => pairs
            .iter()
            .map(|(k, v)| {
                both(
                    mapv_inlineable_one(k, nested),
                    mapv_inlineable_one(v, nested),
                )
            })
            .fold(ok(), both),
        _ => unreachable!("mapv groups cover every form"),
    }
}

fn mapv_inlineable_one(e: &Expr, nested: bool) -> (bool, bool) {
    if let Some(out) = mapv_inl_atom(e, nested) {
        return out;
    }
    if let Some(out) = mapv_inl_seq(e, nested) {
        return out;
    }
    if let Some(out) = mapv_inl_bind(e, nested) {
        return out;
    }
    if let Some(out) = mapv_inl_ctx(e, nested) {
        return out;
    }
    mapv_inl_call(e, nested)
}

/// A `(Math/pow x y)` static call's parts (`None` for any
/// other shape): the head var, the class and member consts, and
/// the value operands.
fn static_pow_shape<'e>(
    head: &'e Expr,
    args: &'e [Expr],
) -> Option<(&'e Var, Value, Value, &'e Expr, &'e Expr)> {
    let Expr::Global(var) = head else {
        return None;
    };
    if var.sym.namespace() != Some("clojure.core") || var.sym.name() != "__static*" {
        return None;
    }
    let [fqn, member, x, y] = args else {
        return None;
    };
    let (Some(fqn), Some(member)) = (str_const(fqn), str_const(member)) else {
        return None;
    };
    (&fqn[..] == "java.lang.Math" && &member[..] == "pow").then_some((
        var,
        Value::Str(fqn),
        Value::Str(member),
        x,
        y,
    ))
}

/// A `(Math/abs x)` static call's parts (`None` for any other
/// shape): the head var, the class and member consts, and the
/// value operand.
fn static_abs_shape<'e>(
    head: &'e Expr,
    args: &'e [Expr],
) -> Option<(&'e Var, Value, Value, &'e Expr)> {
    let Expr::Global(var) = head else {
        return None;
    };
    if var.sym.namespace() != Some("clojure.core") || var.sym.name() != "__static*" {
        return None;
    }
    let [fqn, member, x] = args else {
        return None;
    };
    let (Some(fqn), Some(member)) = (str_const(fqn), str_const(member)) else {
        return None;
    };
    (&fqn[..] == "java.lang.Math" && &member[..] == "abs").then_some((
        var,
        Value::Str(fqn),
        Value::Str(member),
        x,
    ))
}

/// A string constant's text (quoted or literal).
fn str_const(e: &Expr) -> Option<Arc<str>> {
    if let Expr::Quote(Value::Str(s)) | Expr::Literal(Value::Str(s)) = e {
        Some(Arc::clone(s))
    } else {
        None
    }
}

fn is_native_static(eval: &mut Evaluator, var: &Var) -> bool {
    let root = eval.deref_var_cached(var.id, &var.sym);
    let Some(want) = eval.static_fp else {
        return false;
    };
    crate::ext::as_native(&root).is_some_and(|native| {
        matches!(native.func, crate::ext::NativeTarget::Ptr(f) if std::ptr::fn_addr_eq(f, want))
    })
}

/// A `(= local "lit")` test's parts in either order (`None`
/// for any other shape): the call, the local's index, the local
/// form, and the literal string.
fn cond_dispatch_head(test: &Expr) -> Option<(&DirectCall, usize, &Expr, &Arc<str>)> {
    let Expr::DirectNative(call) = test else {
        return None;
    };
    let ([a, b], Some("=")) = (&call.args[..], crate::vm_ops::core_name(call)) else {
        return None;
    };
    match (a, b) {
        (Expr::Local(i), Expr::Literal(Value::Str(s))) => Some((call, *i, a, s)),
        (Expr::Literal(Value::Str(s)), Expr::Local(i)) => Some((call, *i, b, s)),
        _ => None,
    }
}

/// Snapshot owned direct-call sites for a fused shape (a
/// rebound op falls back).
fn shape_sites(sites: &[Arc<DirectCall>]) -> Vec<crate::vm_ops::Site> {
    sites
        .iter()
        .map(|c| crate::vm_ops::Site::new(Arc::clone(c)))
        .collect()
}

/// Snapshot borrowed direct-call sites for a fused shape.
fn shape_sites_ref(sites: &[&DirectCall]) -> Vec<crate::vm_ops::Site> {
    sites
        .iter()
        .map(|c| crate::vm_ops::Site::new(site_of(c)))
        .collect()
}

/// Whether every fused-shape site still holds.
fn sites_ok(sites: &[crate::vm_ops::Site], ev: &mut Evaluator) -> bool {
    sites.iter().all(|s| s.valid(ev))
}

/// Replay a freeze-plan into the running frame.
fn freeze_regs(f: &mut Frame<'_>, frozen: &[(usize, usize, usize)]) {
    for (_, src, dst) in frozen {
        f.regs[*dst] = f.regs[*src].clone();
    }
}

/// A direct call's site record (the analyzed call minus its
/// argument forms, which compile to operands).
fn site_of(call: &DirectCall) -> Arc<DirectCall> {
    Arc::new(DirectCall {
        var: call.var.clone(),
        expect: Arc::clone(&call.expect),
        func: call.func.clone(),
        owned: call.owned.clone(),
        fast: call.fast,
        args: Vec::new(),
        span: call.span,
    })
}

/// [`direct_slow`] over already-evaluated args.
pub(crate) fn direct_slow_values(
    ev: &mut Evaluator,
    site: &DirectCall,
    mut values: SmallVec<[Value; 4]>,
) -> Result<Value, Signal> {
    let callee = ev.deref_var_cached(site.var.id, &site.var.sym);
    call_value(ev, &callee, &mut values, site.span)
}

#[cfg(test)]
mod tests {
    use clj_value::Value;

    #[test]
    fn deque_shape_leaves_computed_names_to_general_invocation() {
        use super::{Expr, Var};

        let head = Expr::Global(Var {
            id: 0,
            sym: clj_value::Symbol::new(Some("clojure.core"), "__meth*"),
        });
        assert!(super::deque_method_shape(&head, &[Expr::Local(0), Expr::Local(1)]).is_none());
    }

    #[test]
    fn static_pow_shape_leaves_computed_names_to_general_invocation() {
        use super::{Expr, Var};

        let head = Expr::Global(Var {
            id: 0,
            sym: clj_value::Symbol::new(Some("clojure.core"), "__static*"),
        });
        let pow = clj_value::Value::Str("pow".into());
        // Computed names (not string consts) never match.
        assert!(
            super::static_pow_shape(
                &head,
                &[
                    Expr::Local(0),
                    Expr::Quote(pow.clone()),
                    Expr::Local(1),
                    Expr::Local(2)
                ]
            )
            .is_none()
        );
        assert!(
            super::static_pow_shape(
                &head,
                &[
                    Expr::Quote(pow.clone()),
                    Expr::Local(0),
                    Expr::Local(1),
                    Expr::Local(2)
                ]
            )
            .is_none()
        );
        // Other classes, members, and arities never match.
        let math = clj_value::Value::Str("java.lang.Math".into());
        assert!(
            super::static_pow_shape(
                &head,
                &[
                    Expr::Quote(math.clone()),
                    Expr::Quote(pow.clone()),
                    Expr::Local(0)
                ]
            )
            .is_none()
        );
        assert!(
            super::static_pow_shape(
                &head,
                &[
                    Expr::Quote(math),
                    Expr::Quote(pow),
                    Expr::Local(0),
                    Expr::Local(1),
                    Expr::Local(2)
                ]
            )
            .is_none()
        );
    }

    #[test]
    fn is_native_static_uninstalled_is_false() {
        use super::Var;

        let mut eval = crate::eval::Evaluator::new_bare("user");
        let var = Var {
            id: 0,
            sym: clj_value::Symbol::new(Some("clojure.core"), "__static*"),
        };
        assert!(!super::is_native_static(&mut eval, &var));
    }

    #[test]
    fn vec_concat_fuses_parts_and_falls_back_on_redefinition() {
        // `(vec (concat ...))` splices without the lazy seq. The
        // fallback runs calls compiled fused before the rebind.
        let mut eval = crate::boot();
        eval.eval_source("(defn vc2 [a b] (vec (concat a b)))")
            .unwrap();
        for src in [
            "(= (vec (concat [1 2] [3])) [1 2 3])",
            "(= (vec (concat nil [1] nil [2 3] nil)) [1 2 3])",
            "(= (vec (concat)) [])",
            "(= (vec (concat [1] (list 2 3) (range 3 5))) [1 2 3 3 4])",
            "(= (vec (concat \"ab\" [1])) [\\a \\b 1])",
            "(= (try (vec (concat [1] 2)) (catch IllegalArgumentException _ :err)) :err)",
            // Runs of longs copy whole: windows, ranges, nils, vectors.
            "(= (vec (concat (subvec [1 2 3 4] 1 3) (range 5 8) nil [9])) [2 3 5 6 7 9])",
            "(= (vec (concat (range 10 0 -3) [])) [10 7 4 1])",
            // Anything else splices item by item.
            "(= (vec (concat (subvec [:a :b :c] 1) [1])) [:b :c 1])",
            "(= (vec (concat (range 0.5 2) [1])) [0.5 1.5 1])",
            "(= (vec (concat [1.5] [2])) [1.5 2])",
            "(= (vc2 [1 2] [3]) [1 2 3])",
            "(= (with-redefs [concat (fn [& _] [:rebound])] (vc2 [1] [2])) [:rebound])",
            "(= (with-redefs [vec (fn [_] :v)] (vc2 [1] [2])) :v)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn mapv_inline_runs_literal_bodies_without_calls() {
        // `(mapv (fn [x] ...) coll)` over a one-arg anonymous fn
        // inlines the body per item; captures resolve, and the rest
        // falls back.
        let mut eval = crate::boot();
        eval.eval_source("(defn mv2 [c] (mapv (fn [x] (* x 2)) c))")
            .unwrap();
        eval.eval_source("(defn plus1 [x] (+ x 1))").unwrap();
        // A hot call-bearing site tiers up past 64 items (the
        // later calls run natively); results match either way.
        eval.eval_source("(defn tiermv [c] (mapv (fn [x] (plus1 (* x x))) c))")
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                eval.eval_source(
                    "(= (tiermv (vec (range 40))) (vec (map #(+ (* % %) 1) (range 40))))"
                )
                .unwrap()
                .last(),
                Some(&Value::Bool(true)),
            );
        }
        // A call-bearing body the scalar tier declines walks
        // inline at any heat.
        eval.eval_source("(defn tiermv2 [c] (mapv (fn [x] [(plus1 x)]) c))")
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                eval.eval_source(
                    "(= (tiermv2 (vec (range 40))) (vec (map #(vector (plus1 %)) (range 40))))"
                )
                .unwrap()
                .last(),
                Some(&Value::Bool(true)),
            );
        }
        for src in [
            "(= (mapv (fn [x] (* x 2)) [1 2 3]) [2 4 6])",
            "(= (let [k 10] (mapv (fn [x] (+ x k)) [1 2])) [11 12])",
            "(= (mapv (fn [x] (if (pos? x) :p :n)) [-1 2]) [:n :p])",
            "(= (mapv (fn [x] x) nil) [])",
            "(= (mapv (fn [[a b]] (+ a b)) [[1 2] [3 4]]) [3 7])",
            "(= (mapv (fn [[[a b] c]] (+ a b c)) [[[1 2] 3]]) [6])",
            "(= (mapv (fn [{x :x y :y}] (+ x y)) [{:x 1 :y 2}]) [3])",
            "(= (mapv (fn [{x :x :or {x 9}}] x) [{:x 1} {}]) [1 9])",
            "(= (mapv (fn [[x :as v]] [x v]) [[1 2]]) [[1 [1 2]]])",
            "(= (let [u [1]] (mapv (fn [x] (+ x (first u))) u)) [2])",
            "(= (let [k 5] (mapv (fn [{x :x :or {x k}}] x) (vector {} k))) [5 5])",
            "(= (let [o 100] ((fn [c] (mapv (fn [x] (+ x o c)) [1 2])) 10)) [111 112])",
            "(= (mapv #(Long/parseLong %) [\"1\" \"2\"]) [1 2])",
            "(= (mapv #(Integer/parseInt %) [\"3\"]) [3])",
            "(= (mapv (fn [s] (Long/parseLong s)) [\"4\"]) [4])",
            "(= (mapv (fn [[x]] (Long/parseLong x)) [[\"5\"]]) [5])",
            "(= (mapv (fn [f] (f 1)) [inc]) [2])",
            "(= (nth (mapv (fn [x] (+ (* x x) 1)) (range 100)) 7) 50)",
            "(= (mapv (fn [c] c) \"ab\") [\\a \\b])",
            "(= (mapv (fn [x] (plus1 x)) [1]) [2])",
            "(= (mapv (fn [s] (Long/parseLong s 16)) [\"ff\"]) [255])",
            "(= (mapv (fn [x] (Long/bitCount x)) [255]) [8])",
            "(= (mapv str [1 2]) [\"1\" \"2\"])",
            "(= (mapv (fn ([x] x) ([x y] y)) [1]) [1])",
            "(= (mapv (fn [& xs] xs) [1]) [[1]])",
            "(= (mapv (fn foo [x] x) [1 2]) [1 2])",
            "(= (mapv (fn [x] ((fn [y] y) x)) [1 2]) [1 2])",
            "(= (mapv (fn [x] (loop [i x] (if (zero? i) :d (recur (dec i))))) [2]) [:d])",
            "(= (try (mapv (fn [x] x) 5) (catch IllegalArgumentException _ :err)) :err)",
            "(= (let [p {:a 1}] (mapv (fn [k] (get p k)) (keys p))) [1])",
            "(= (mv2 [1 2]) [2 4])",
            "(= (with-redefs [mapv (fn [& _] :v)] (mv2 [1])) :v)",
            "(= (with-redefs [mapv (fn [& _] :v)] (mapv (fn [x] x) [1])) :v)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn reduce_inline_runs_literal_bodies_without_calls() {
        // `(reduce (fn [a x] ...) init coll)` threads the
        // accumulator through registers; the rest falls back.
        let mut eval = crate::boot();
        eval.eval_source("(defn rd2 [c] (reduce (fn [a x] (+ a x)) 0 c))")
            .unwrap();
        // A hot call-bearing site tiers up past 64 items; a
        // declined body walks inline at any heat.
        eval.eval_source("(defn rplus1 [x] (+ x 1))").unwrap();
        eval.eval_source("(defn tierrd [c] (reduce (fn [a x] (+ a (rplus1 x))) 0 c))")
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                eval.eval_source("(= (tierrd (vec (range 40))) 820)")
                    .unwrap()
                    .last(),
                Some(&Value::Bool(true)),
            );
        }
        eval.eval_source("(defn tierrd2 [c] (reduce (fn [a x] (conj a (rplus1 x))) [] c))")
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                eval.eval_source("(= (tierrd2 (vec (range 40))) (vec (range 1 41)))")
                    .unwrap()
                    .last(),
                Some(&Value::Bool(true)),
            );
        }
        for src in [
            "(= (reduce (fn [a x] (+ a x)) 0 [1 2 3]) 6)",
            "(= (reduce (fn bar [a x] (+ a x)) 0 [1 2]) 3)",
            "(= (reduce (fn [a & xs] a) 0 [1]) 0)",
            "(= (rd2 [1 2]) 3)",
            "(= (with-redefs [reduce (fn [& _] :v)] (rd2 [1])) :v)",
            "(= (let [k 10] (reduce (fn [a x] (+ a (* x k))) 0 [1 2])) 30)",
            "(= (reduce (fn [a x] (if (pos? x) (inc a) a)) 0 [-1 2 -3 4]) 2)",
            "(= (reduce (fn [a x] (+ a x)) 99 nil) 99)",
            "(= (reduce (fn [a x] (if (> x 2) (reduced a) (+ a x))) 0 [1 2 3 4]) 3)",
            "(= (reduce (fn [a x] (+ a x)) 0 (range 4)) 6)",
            "(= (let [p {:a 1}] (reduce (fn [a k] (conj a (get p k))) [] (keys p))) [1])",
            "(= (reduce + 0 [1 2 3]) 6)",
            "(= (reduce + 0.0 [1 2]) 3.0)",
            "(= (try (reduce + 9223372036854775807 [1]) (catch ArithmeticException _ :err)) :err)",
            "(= (with-redefs [+ (fn [& _] :v)] (reduce + 0 [1])) :v)",
            "(= (reduce (fn ([a x] (+ a x)) ([a x y] x)) 0 [1 2]) 3)",
            "(= (reduce (fn [a [x y]] (+ a x y)) 0 [[1 2]]) 3)",
            "(= (reduce (fn [[q d] w] (if (neg? w) [(conj q w) d] [q (conj d w)])) [[] []] [1 -2]) [[-2] [1]])",
            "(= (reduce (fn [[x m] [q e]] [(+ x (* q e)) (inc m)]) [0 0] {1 10, 2 20}) [50 2])",
            "(= (reduce (fn [[a [b c]] x] [(+ a x) [(+ b x) (+ c x)]]) [0 [0 0]] [1 2]) [3 [3 3]])",
            "(= (reduce (fn [{a :a} x] (assoc {:a a} :a (+ a x))) {:a 10} [1 2]) {:a 13})",
            "(= (try (reduce (fn [{a :a} x] (+ a x)) {:a 10} [1 2]) (catch NullPointerException _ :npe)) :npe)",
            "(= (let [d [10 20]] (reduce (fn [a x] (+ a x (first d))) 0 d)) 50)",
            "(= (let [d 100] (reduce (fn [a x] (+ a x d)) d [1 2])) 303)",
            "(= (reduce (fn [a x] (+ a x)) 0 (eduction (map inc) [1 2 3])) 9)",
            "(= (let [k 100] (reduce (fn [a x] (+ a x k)) 0 (eduction (map inc) [1 2]))) 205)",
            "(= (reduce (fn [a x] (+ a (* x x))) 0 (range 100)) 328350)",
            "(= (reduce (fn [a x] (conj a x)) [] (range 20)) (vec (range 20)))",
            "(= (let [o 100] ((fn [c] (reduce (fn [a x] (+ a x o c)) 0 [1 2])) 10)) 223)",
            "(= (try (reduce (fn [a x] x) 0 5) (catch IllegalArgumentException _ :err)) :err)",
            "(= (with-redefs [reduce (fn [& _] :v)] (reduce (fn [a x] x) 0 [1])) :v)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn vec_concat_owned_walks_non_vector_parts() {
        // Defensive: the fused call filters to vectors first, so
        // this arm only runs when called directly.
        let mut eval = crate::boot();
        let range = eval.eval_source("(range 3)").unwrap().pop().unwrap();
        let mut parts: smallvec::SmallVec<[Value; 4]> = smallvec::SmallVec::new();
        parts.push(Value::Vector(clj_value::Vector::from_ints(vec![9])));
        parts.push(range);
        let out = crate::coll::vec_concat_owned(&mut eval, parts).unwrap();
        let mut eval2 = crate::boot();
        let want = eval2.eval_source("[9 0 1 2]").unwrap().pop().unwrap();
        assert_eq!(out, want);
    }

    #[test]
    fn some_inline_runs_literal_bodies_without_calls() {
        // `(some (fn [x] ...) coll)` returns the first truthy
        // value, stopping early; the rest falls back.
        let mut eval = crate::boot();
        eval.eval_source("(defn sm2 [c] (some (fn [x] (and (pos? x) x)) c))")
            .unwrap();
        eval.eval_source("(defn splus1 [x] (+ x 1))").unwrap();
        eval.eval_source("(defn tiersm [c] (some (fn [x] (splus1 x)) c))")
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                eval.eval_source("(= (tiersm (vec (range 40))) 1)")
                    .unwrap()
                    .last(),
                Some(&Value::Bool(true)),
            );
        }
        for src in [
            "(= (some (fn [x] (and (pos? x) x)) [-1 0 3]) 3)",
            "(= (some (fn [x] (and (pos? x) x)) [-1 0]) nil)",
            "(= (some (fn [x] false) [1 2]) nil)",
            "(= (some (fn [[a b]] (and (= a 1) b)) [[0 9] [1 7]]) 7)",
            "(= (some (fn [[rx0 _ rx1 _]] (and (= rx0 1) rx1)) [[0 0 0 0] [1 2 3 4]]) 3)",
            "(= (let [k 2] (some (fn [x] (and (= x k) :hit)) [1 2 3])) :hit)",
            "(= (some (fn [x] x) nil) nil)",
            "(= (some (fn [x] x) []) nil)",
            "(= (let [seen (atom [])] (some (fn [x] (swap! seen conj x) (= x 2)) [1 2 3]) @seen) [1 2])",
            "(= (some (fn [x] x) {:a 1}) [:a 1])",
            "(= (some (fn [_] :never) {}) nil)",
            "(= (some (fn [[k v]] (when (= v 2) k)) (sorted-map :a 1 :b 2 :c 3)) :b)",
            "(= (some (fn [[k v]] (when (= v 9) k)) (sorted-map :a 1)) nil)",
            "(= (some pos? [1]) true)",
            "(= (some (fn bar [x] x) [1]) 1)",
            "(= (some (fn [x] ((fn [y] y) x)) [1]) 1)",
            "(= (sm2 [-1 4]) 4)",
            "(= (with-redefs [some (fn [& _] :v)] (sm2 [1])) :v)",
            "(= (with-redefs [some (fn [& _] :v)] (some (fn [x] x) [1])) :v)",
            "(= (try (some (fn [x] x) 5) (catch IllegalArgumentException _ :err)) :err)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn every_inline_runs_literal_bodies_without_calls() {
        // `(every? (fn [x] ...) coll)` stops false at the first
        // falsy value; the rest falls back.
        let mut eval = crate::boot();
        eval.eval_source("(defn ev2 [c] (every? (fn [x] (pos? x)) c))")
            .unwrap();
        eval.eval_source("(defn eplus1 [x] (+ x 1))").unwrap();
        eval.eval_source("(defn tierev [c] (every? (fn [x] (pos? (eplus1 x))) c))")
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                eval.eval_source("(= (tierev (vec (range 40))) true)")
                    .unwrap()
                    .last(),
                Some(&Value::Bool(true)),
            );
        }
        for src in [
            "(= (every? (fn [x] (pos? x)) [1 2]) true)",
            "(= (every? (fn [x] (pos? x)) [1 -2]) false)",
            "(= (every? (fn [x] (pos? x)) []) true)",
            "(= (every? (fn [x] (pos? x)) nil) true)",
            "(= (every? (fn [[a b]] (= a b)) [[1 1] [2 2]]) true)",
            "(= (let [k 0] (every? (fn [x] (> x k)) [1 2])) true)",
            "(= (let [seen (atom [])] (every? (fn [x] (swap! seen conj x) (pos? x)) [1 -2 3]) @seen) [1 -2])",
            "(= (every? pos? [1]) true)",
            "(= (every? (fn bar [x] x) [1]) true)",
            "(= (ev2 [3]) true)",
            "(= (with-redefs [every? (fn [& _] :v)] (ev2 [1])) :v)",
            "(= (with-redefs [every? (fn [& _] :v)] (every? (fn [x] x) [1])) :v)",
            "(= (try (every? (fn [x] x) 5) (catch IllegalArgumentException _ :err)) :err)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn update_reduce_paired_rows() {
        // `(reduce (fn [[a b] r] (if test [(assoc a r va) (assoc b
        // r vb)] [a b])) [a0 b0] idxs)` and its near-misses and
        // exotic inputs answer like Clojure (the paired-row reduce
        // runs through the generic tuple accumulator).
        let mut eval = crate::boot();
        for src in [
            // Match: buffers take then keep.
            "(= (let [nt [1 1] a0 [0 0] b0 [[0 0] [2 2]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 1) (assoc b r 2)] [a b])) [a0 b0] [0 1])) [[1 0] [2 [2 2]]])",
            // Match: compare operands swapped.
            "(= (let [nt [1 1] a0 [0 0] b0 [[2 2] [0 0]]] (reduce (fn [[a b] r] (if (pos? (compare (nth b r) nt)) [(assoc a r 1) (assoc b r 2)] [a b])) [a0 b0] [0 1])) [[1 0] [2 [0 0]]])",
            // Match: bound nt of unequal length (slow compare).
            "(= (let [nt [1 1 1] a0 [0 0] b0 [[0 0] [0 0]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 1) (assoc b r 2)] [a b])) [a0 b0] [0 1])) [[1 1] [2 2]])",
            // Match: empty idxs keeps the seed.
            "(= (let [nt [1 1] a0 [0 0] b0 [[0 0] [0 0]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 1) (assoc b r 2)] [a b])) [a0 b0] [])) [[0 0] [[0 0] [0 0]]])",
            // Match: short a switches to values, then keeps twice.
            "(= (let [nt [1 1] a0 [0] b0 [[0 0] [2 2] [3 3]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [a0 b0] [0 1 2])) [[9] [8 [2 2] [3 3]]])",
            // Match: short a switches to values, then extends.
            "(= (let [nt [1 1] a0 [0] b0 [[0 0] [0 0]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [a0 b0] [0 1])) [[9 9] [8 8]])",
            // Match: scalar inits decline the walk, run plain.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [0 0] [])) [0 0])",
            // Match: all keeps leave the buffers alone.
            "(= (let [nt [0 0] a0 [0 0] b0 [[0 0] [0 0]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 1) (assoc b r 2)] [a b])) [a0 b0] [0 1])) [[0 0] [[0 0] [0 0]]])",
            // Match: string rows (slow compare, values cloned).
            "(= (let [nt [\"b\"] a0 [\"a\" \"a\"] b0 [[\"a\"] [\"c\"]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r \"x\") (assoc b r \"y\")] [a b])) [a0 b0] [0 1])) [[\"x\" \"a\"] [\"y\" [\"c\"]]])",
            // Match: outer-local write values.
            "(= (let [nt [1 1] x 1 y 2 a0 [0 0] b0 [[0 0] [2 2]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r x) (assoc b r y)] [a b])) [a0 b0] [0 1])) [[1 0] [2 [2 2]]])",
            // Decline: named fn (analyzes to LetFn, not Fn).
            "(= (reduce (fn up [[a b] r] (if (pos? (compare [1 1] (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] [0]) [[9 0] [8]])",
            // Decline: rest param.
            "(= (reduce (fn [[a b] r & _] (if (pos? (compare [1 1] (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] [0]) [[9 0] [8]])",
            // Decline: scalar acc param.
            "(= (reduce (fn [s r] (if (pos? r) (inc s) s)) 0 [1 0]) 1)",
            // Decline: destructured r param.
            "(= (reduce (fn [[a b] [r]] (if true [(assoc a r 9) b] [a b])) [[0 0] [0]] [[0]]) [[9 0] [0]])",
            // Decline: multi-form body.
            "(= (reduce (fn [[a b] r] r (if (pos? (compare [1 1] (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] [0]) [[9 0] [8]])",
            // Decline: non-if body.
            "(= (reduce (fn [[a b] r] [(assoc a r 9) b]) [[0 0] [0]] [0]) [[9 0] [0]])",
            // Decline: test is not pos?.
            "(= (reduce (fn [[a b] r] (if (> r 0) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] [0]) [[0 0] [[0 0]]])",
            // Decline: compare over two nths.
            "(= (reduce (fn [[a b] r] (if (pos? (compare (nth a r) (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[[1 1]] [[0 0]]] [0]) [[9] [8]])",
            // Decline: compare over no nth.
            "(= (reduce (fn [[a b] r] (if (pos? (compare 1 2)) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] [0]) [[0 0] [[0 0]]])",
            // Decline: nth over the wrong slots.
            "(= (reduce (fn [[a b] r] (if (pos? (compare [1 1] (nth a r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[[0 0] [0 0]] [[0 0] [0 0]]] [0 1]) [[9 9] [8 8]])",
            // Decline: nt reads a param (compare is -1, keeps).
            "(= (reduce (fn [[a b] r] (if (pos? (compare a (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[[1 1]] [[0 0]]] [0]) [[[1 1]] [[0 0]]])",
            // Decline: nt reads a global.
            "(= (reduce (fn [[a b] r] (if (pos? (compare + (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] []) [[0 0] [[0 0]]])",
            // Decline: take arm keeps instead.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [a b] [a b])) [[0 0] [[0 0]]] [0])) [[0 0] [[0 0]]])",
            // Decline: take arm assocs one row.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) b] [a b])) [[0 0] [[0 0]]] [0])) [[9 0] [[0 0]]])",
            // Decline: take arm assocs the wrong row.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc b r 1) (assoc b r 2)] [a b])) [[0 0] [[0 0]]] [0])) [[1] [2]])",
            // Decline: take value reads a param.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r r) (assoc b r 2)] [a b])) [[0 0] [[0 0]]] [0])) [[0 0] [2]])",
            // Decline: take index is not r.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a 0 1) (assoc b r 2)] [a b])) [[0 0] [[0 0]]] [0])) [[1 0] [2]])",
            // Decline: take arm is not a pair.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) a [a b])) [[0 0] [[0 0]]] [0])) [0 0])",
            // Decline: take arm holds one row.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9)] [a b])) [[0 0] [[0 0]]] [0])) [[9 0]])",
            // Decline: keep arm drops a row.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a a])) [[0 0] [[0 0]]] [0])) [[9 0] [8]])",
            // Decline: keep arm swaps the rows.
            "(= (let [nt [0 0]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [b a])) [[0 0] [[0 0]]] [0])) [[[0 0]] [0 0]])",
            // Decline: keep arm is not a pair.
            "(= (let [nt [0 0]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] a)) [[0 0] [[0 0]]] [0])) [0 0])",
            // Decline: keep arm holds three rows.
            "(= (let [nt [0 0]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b b])) [[0 0] [[0 0]]] [0])) [[0 0] [[0 0]] [[0 0]]])",
            // Decline: seed is not a pair.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [0 0 0] [])) [0 0 0])",
            // Decline: seed is not a vector.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) 0 [])) 0)",
            // Decline: seed rows are inline literals.
            "(= (let [nt [1 1]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0] [2 2]]] [0 1])) [[9 0] [8 [2 2]]])",
            // Decline: nt is an inline literal.
            "(= (reduce (fn [[a b] r] (if (pos? (compare [1 1] (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] [0]) [[9 0] [8]])",
            // Decline: acc pattern binds a rest.
            "(= (reduce (fn [[a & xs] r] r) [0 0] [5]) 5)",
            // Decline: acc takes one param.
            "(= (reduce (fn [x] 42) 0 []) 0)",
            // Decline: nth over a literal.
            "(= (reduce (fn [[a b] r] (if (pos? (compare (nth [5] r) (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [[0 0] [[0 0]]] []) [[0 0] [[0 0]]])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Map idxs walk entries: the fused body throws exactly like
        // the source step over a bad index.
        assert!(
            eval.eval_source(
                "(let [nt [1 1] a0 [0] b0 [[0 0]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [a0 b0] {0 0}))"
            )
            .is_err()
        );
        // A rebound assoc misses the fused sites: the call compiled
        // fused runs the ordinary code instead.
        eval.eval_source(
            "(defn ur2 [nt a0 b0] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 1) (assoc b r 2)] [a b])) [a0 b0] [0]))",
        )
        .unwrap();
        assert_eq!(
            eval.eval_source(
                "(= (with-redefs [assoc (fn [c i v] :x)] (ur2 [1 1] [0 0] [[0 0]])) [:x :x])"
            )
            .unwrap()
            .last(),
            Some(&Value::Bool(true)),
        );
        // A scalar row and a negative index throw exactly like the
        // source steps.
        for src in [
            "(let [nt [1 1] a0 [0 0] b0 [0 [0 0]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [a0 b0] [0 1]))",
            "(let [nt [1 1] a0 [0] b0 [[0 0] [2 2]]] (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r 9) (assoc b r 8)] [a b])) [a0 b0] [0 -1]))",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
    }

    #[test]
    fn reduce_add_map_fuses_sums_over_maps() {
        // `(reduce f init (map fn coll))` walks the coll directly
        // (no map thunk), folding the inlined body per item; the
        // rest falls back.
        let mut eval = crate::boot();
        for src in [
            "(= (reduce + 0 (map (fn [x] (* x x)) [1 2 3])) 14)",
            "(= (reduce + 0.0 (map (fn [[a b]] (+ a b)) [[1 2] [3 4]])) 10.0)",
            "(= (let [k 10] (reduce + 0 (map (fn [x] (+ x k)) [1 2]))) 23)",
            "(= (reduce + 99 (map (fn [x] x) [])) 99)",
            "(= (reduce + 99 (map (fn [x] x) nil)) 99)",
            "(= (reduce + 0 (map (fn [x] (* x 2)) (range 5))) 20)",
            "(= (reduce + 0 (map (fn [e] 1) {:a 1 :b 2})) 2)",
            "(= (reduce + 0 (map * [1 2] [3 4])) 11)",
            "(= (reduce + 0 (map inc [1 2])) 5)",
            "(= (let [n (atom 0)] (reduce + (do (swap! n inc) 0) (map (fn [x] x) [1])) @n) 1)",
            "(= (with-redefs [+ (fn [& xs] :v)] (reduce + 0 (map (fn [x] x) [1]))) :v)",
            "(= (let [+ *] (reduce + 1 (map (fn [x] x) [2 3]))) 6)",
            "(= (reduce * 1 (map (fn [x] x) [2 3])) 6)",
            "(= (reduce ((fn [] +)) 0 (map (fn [x] x) [1])) 1)",
            "(= (reduce + 0 (map (fn [& xs] (count xs)) [[1] [2]])) 2)",
            "(= (reduce + 0 (map (fn nm [x] x) [1 2])) 3)",
            "(= (reduce + 0 (map (fn [x] ((fn [y] y) x)) [1 2])) 3)",
            "(= (with-redefs [map (fn [& _] :v)] (try (reduce + 0 (map (fn [x] x) [1])) (catch IllegalArgumentException _ :err))) :err)",
            "(= (with-redefs [reduce (fn [& _] :v)] (reduce + 0 (map (fn [x] x) [1]))) :v)",
            "(= (let [m (map inc [1 2])] (reduce + 0 m)) 5)",
            "(= (reduce + 0 (filter pos? [-1 2])) 2)",
            "(= (reduce + (map (fn [x] (* x x)) [1 2 3])) 14)",
            "(= (reduce + (map (fn [x] x) [])) 0)",
            "(= (reduce + (map (fn [x] x) nil)) 0)",
            "(= (reduce + (map (fn [x] \"a\") [1])) \"a\")",
            "(= (reduce + (map (fn [[a b]] (+ a b)) [[1 2]])) 3)",
            "(= (reduce max 0 (map (fn [x] (* x x)) [1 2 3])) 9)",
            "(= (reduce min 9 (map (fn [x] (* x x)) [1 2 3])) 1)",
            "(= (reduce max (map (fn [x] x) [1 3 2])) 3)",
            "(= (let [f (fn [a x] (if (> x 2) (reduced :stop) (+ a x)))] (reduce f 0 (map (fn [x] x) [1 2 3 4]))) :stop)",
            "(= (let [f (fn [a x] (+ a x))] (reduce f 0 (map (fn [x] x) [1 2 3]))) 6)",
            "(= (reduce str \"\" (map (fn [x] x) [1 2])) \"12\")",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // A rebound `+` over a fused site must not poison later
        // ones (the `+` read never moves).
        assert_eq!(
            eval.eval_source("(do (with-redefs [+ (fn [& xs] :v)] (reduce + 0 (map (fn [x] x) [1]))) (let [+ *] (reduce + 1 (map (fn [x] x) [2 3]))))")
                .unwrap()
                .last(),
            Some(&Value::Int(6)),
        );
    }

    #[test]
    fn some_compare_searches_without_calls() {
        // `(some (fn [[a ...]] bool) coll)` with boolean
        // combinations of comparisons evaluates directly; the rest
        // falls back.
        let mut eval = crate::boot();
        let before = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            "(= (some (fn [[a b]] (and (= a 1) (= b 2))) [[0 0] [1 2] [3 4]]) true)",
            "(= (some (fn [[a b]] (and (= a 1) (= b 2))) [[0 0] [3 4]]) nil)",
            "(= (some (fn [[a b]] (or (= a 1) (= b 2))) [[0 0] [0 2]]) true)",
            "(= (some (fn [[a b]] (not (= a 1))) [[1 1] [0 0]]) true)",
            "(= (some (fn [[a b]] (and (> a 0) (< b 3))) [[0 0] [1 2]]) true)",
            "(= (some (fn [[a b]] (and (>= a 1) (<= b 2))) [[0 0] [1 2]]) true)",
            "(= (some (fn [[a b]] (and (not= a 0) (= b 2))) [[0 0] [1 2]]) true)",
            "(= (let [x 1] (some (fn [[a b]] (= a x)) [[0 0] [1 2]])) true)",
            "(= (let [ys [7 8]] (some (fn [[a b]] (= a (nth ys 0))) [[0 0] [7 2]])) true)",
            "(= (let [ys [7 8] j 0] (some (fn [[a b]] (= b (nth ys (inc j)))) [[0 0] [1 8]])) true)",
            "(= (let [ys [7 8] j 1] (some (fn [[a b]] (= a (nth ys j))) [[0 0]])) nil)",
            "(= (some (fn [[a b]] (= a (nth [7 8] 1))) [[0 0] [8 2]]) true)",
            "(= (some (fn [[a b]] (and (= a 1) (= b 2))) []) nil)",
            "(= (some (fn [[a b c d]] (and (or (= a 1) (= c 1)) (<= b 2))) [[0 9 0 9] [9 1 1 9]]) true)",
            "(= (some (fn [[a b]] (= a :x)) {:x [1 2]}) true)",
            "(= (some (fn [x] (= x 1)) [0 1]) true)",
            "(= (some (fn [[a b]] (+ a b)) [[1 2]]) 3)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "some-compare never fused");
    }

    #[test]
    fn some_compare_matches_inc_key() {
        let mut eval = crate::boot();
        let before = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let src = "(= (let [ys [7 8] j 0] (some (fn [[a b]] (= b (nth ys (inc j)))) [[0 0] [1 8]])) true)";
        assert_eq!(
            eval.eval_source(src).unwrap().last(),
            Some(&Value::Bool(true)),
            "{src}"
        );
        let after = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "inc-key shape never fused");
    }

    #[test]
    fn some_compare_matches_three_and() {
        let mut eval = crate::boot();
        let before = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let src = "(= (some (fn [[a b]] (and (= a 1) (= b 2) (> a 0))) [[0 0] [1 2]]) true)";
        assert_eq!(
            eval.eval_source(src).unwrap().last(),
            Some(&Value::Bool(true)),
            "{src}"
        );
        let after = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "three-and shape never fused");
    }

    #[test]
    fn some_compare_matches_motion_rays() {
        let mut eval = crate::boot();
        let before = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let src = "(= (let [x 1 ys [0 5] j 0] (some (fn [[ex lo hi]] (and (= ex x) (<= lo (nth ys j)) (<= (nth ys (inc j)) hi))) [[9 9 9] [1 0 9]])) true)";
        assert_eq!(
            eval.eval_source(src).unwrap().last(),
            Some(&Value::Bool(true)),
            "{src}"
        );
        let after = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "motion rays shape never fused");
    }

    #[test]
    fn some_compare_matches_motion_hsealed() {
        let mut eval = crate::boot();
        let before = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let src = "(= (let [y 1 xs [0 5] i 0] (some (fn [[rx0 ry0 rx1 ry1]] (and (or (= ry0 y) (= ry1 y)) (<= rx0 (nth xs i)) (<= (nth xs (inc i)) rx1))) [[9 9 9 9] [0 1 9 9]])) true)";
        assert_eq!(
            eval.eval_source(src).unwrap().last(),
            Some(&Value::Bool(true)),
            "{src}"
        );
        let after = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "motion hsealed shape never fused");
    }

    #[test]
    fn some_compare_takes_int_road() {
        let mut eval = crate::boot();
        let before = super::SOME_COMPARE_INT_ITEMS.load(std::sync::atomic::Ordering::Relaxed);
        let src = "(some (fn [[a b]] (and (= a 1) (= b 2))) [[0 0] [1 2] [3 4]])";
        eval.eval_source(src).unwrap();
        let after = super::SOME_COMPARE_INT_ITEMS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "some-compare never took the int road");
    }

    #[test]
    fn some_compare_matches_motion_sealed() {
        // The motion_planning sealed check, verbatim shape.
        let mut eval = crate::boot();
        let before = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let src = "(= (let [x 1 ys [0 5] j 0] (some (fn [[rx0 ry0 rx1 ry1]] (and (or (= rx0 x) (= rx1 x)) (<= ry0 (nth ys j)) (<= (nth ys (inc j)) ry1))) [[9 9 9 9] [1 0 2 9]])) true)";
        assert_eq!(
            eval.eval_source(src).unwrap().last(),
            Some(&Value::Bool(true)),
            "{src}"
        );
        let after = super::SOME_COMPARE_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "motion sealed shape never fused");
    }

    #[test]
    fn some_compare_memoizes_repeat_scans() {
        // Repeat (outer, `nth`) keys over one collection share
        // the memoized scan; a collection switch re-scans; a
        // throwing scan stores nothing.
        let mut eval = crate::boot();
        for src in [
            "(= (let [rs [[0 0] [1 2]] f (fn [x] (some (fn [[a b]] (= a x)) rs))] [(f 1) (f 9) (f 1) (f 9)]) [true nil true nil])",
            "(= (let [r1 [[1 2]] r2 [[9 9]] f (fn [c x] (some (fn [[a b]] (= a x)) c))] [(f r1 1) (f r2 1) (f r1 1)]) [true nil true])",
            "(= (let [ys [0 5] rs [[1 0] [2 9]] f (fn [j] (some (fn [[a b]] (= a (nth ys j))) rs))] [(f 0) (f 1) (f 0)]) [nil nil nil])",
            "(= (let [rs [[1 2]]] [(some (fn [[a b]] (= a 1)) rs) (some (fn [[a b]] (= a 1)) [[9 9]])]) [true nil])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        assert!(
            eval.eval_source("(some (fn [[a b c d]] (= a 1)) [[1 2]])")
                .is_err()
        );
        assert_eq!(
            eval.eval_source("(some (fn [[a b]] (= a 1)) [[0 0] [1 2]])")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        // A rebound `=` over a fused site falls back and stores
        // nothing; later calls scan fresh.
        assert_eq!(
            eval.eval_source("(= (do (with-redefs [= (fn [& xs] :v)] (some (fn [[a b]] (= a 1)) [[1 2]])) (some (fn [[a b]] (= a 1)) [[0 0] [1 2]])) true)")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
    }

    #[test]
    fn some_compare_covers_roads() {
        // Near-miss shapes decline; wide tests, string operands,
        // seq colls, and failing keys run the general, closure,
        // and fallback roads with the same values.
        let mut eval = crate::boot();
        for src in [
            // Shape: multi-arity fn.
            "(= (some (fn ([x] x) ([x y] [x y])) [1 2]) 1)",
            // Shape: rest param.
            "(= (some (fn [x & _] (= x 1)) [0 1]) true)",
            // Shape: vector rest.
            "(= (some (fn [[a & r]] (= a 1)) [[1 2]]) true)",
            // Shape: nested pattern.
            "(= (some (fn [[a [b]]] (= a 1)) [[1 [2]]]) true)",
            // Shape: empty pattern.
            "(= (some (fn [[]] true) [[]]) true)",
            // Shape: two-form body.
            "(= (some (fn [[a b]] (= a 1) (= b 2)) [[0 2]]) true)",
            // Shape: nth over a part.
            "(= (some (fn [[a b]] (= (nth a 0) 1)) [[[1] 2] [[0] 0]]) true)",
            // Shape: computed key.
            "(= (let [ys [7 8] j 0] (some (fn [[a b]] (= a (nth ys (+ j 1)))) [[0 0] [8 2]])) true)",
            // Shape: two-binding and-let.
            "(= (some (fn [[a b]] (let [x 1 y 2] (= a x))) [[1 0]]) true)",
            // Shape: two-form and-let.
            "(= (some (fn [[a b]] (let [x 1] x (= a x))) [[1 0]]) true)",
            // Shape: non-if and-let.
            "(= (some (fn [[a b]] (let [x 1] (= a x))) [[1 0]]) true)",
            // Shape: and-let answering a part.
            "(= (some (fn [[a b]] (let [g (= a 1)] (if g true b))) [[1 0]]) true)",
            // Shape: or-let answering its temp.
            "(= (some (fn [[a b]] (let [g (= a 1)] (if g g g))) [[1 0]]) true)",
            // Road: nine parts skip the flat skeleton.
            "(= (some (fn [[a b c d e f g h i]] (= a 999)) [[1 2 3 4 5 6 7 8 9]]) nil)",
            // Road: general junctions over strings.
            "(= (let [s \"b\"] (some (fn [[a b]] (or (= a s) (= b 1))) [[\"a\" 0] [\"b\" 1]])) true)",
            "(= (let [s \"b\"] (some (fn [[a b]] (not (= a s))) [[\"a\" 0]])) true)",
            "(= (let [s \"b\"] (some (fn [[a b]] (and (= a s) (= b 1))) [[\"a\" 0] [\"b\" 1]])) true)",
            // Road: map misses keep walking.
            "(= (some (fn [[a b]] (= a :y)) {:x [1 2]}) nil)",
            // Road: string operands per operator.
            "(= (let [s \"b\"] (some (fn [[a b]] (not= a s)) [[\"a\" 0] [\"b\" 1]])) true)",
            "(= (let [s \"b\"] (some (fn [[a b]] (< a s)) [[\"a\" 0]])) true)",
            "(= (let [s \"b\"] (some (fn [[a b]] (> a s)) [[\"c\" 0]])) true)",
            "(= (let [s \"b\"] (some (fn [[a b]] (<= a s)) [[\"b\" 0]])) true)",
            "(= (let [s \"b\"] (some (fn [[a b]] (>= a s)) [[\"b\" 0]])) true)",
            // Road: nth over rows off the int road.
            "(= (let [s \"b\" ys [7 8]] (some (fn [[a b]] (and (= a s) (= b (nth ys 0)))) [[\"b\" 7]])) true)",
            "(= (let [s \"xyz\"] (some (fn [[a b]] (= a (nth s 0))) [[\\x 1]])) true)",
            "(= (let [ys '(7 8)] (some (fn [[a b]] (= a (nth ys 0))) [[7 0]])) true)",
            // Road: seq colls step statically and generally.
            "(= (some (fn [[a b]] (= a 2)) '([1 1] [2 2])) true)",
            "(= (some (fn [[a b]] (= a 2)) '((1 1) (2 2))) true)",
            "(= (some (fn [[a b]] (= a \"x\")) '((\"a\" 1) (\"x\" 2))) true)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Failing keys replay ordinarily (closure) or throw like
        // the source (fallback); bad arities error.
        for src in [
            "(let [v [1] s \"x\"] (some (fn [[a b]] (= a (nth v (inc s)))) [[0 0]]))",
            "(let [v [1] k \"x\"] (some (fn [[a b]] (= a (nth v k))) [[0 0]]))",
            "(let [s \"b\" ys [7 8]] (some (fn [[a b]] (and (= a s) (= b (nth ys 5)))) [[\"b\" 7]]))",
            "(some (fn [x y] (= x 1)) [0 1])",
            "(some (fn [[a b]] (= a 1)) '([1] [2 3]))",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
        // A rebound `=` over a fused site falls back.
        eval.eval_source("(def redop2 =)").unwrap();
        eval.eval_source("(defn scmp [c] (some (fn [[a b]] (= a 1)) c))")
            .unwrap();
        assert_eq!(
            eval.eval_source(
                "(= (with-redefs [= (fn [a b] (redop2 a b))] (scmp [[0 0] [1 2]])) true)"
            )
            .unwrap()
            .last(),
            Some(&Value::Bool(true)),
        );
    }

    #[test]
    fn some_compare_dead_arms_hold() {
        // Unreachable guards answer safely when poked directly.
        use super::{CmpFlat, CmpKind, CmpOpnd, CmpT, Expr, Pattern};
        assert!(super::cmp_kind("foo").is_none());
        // The static road never sees nine parts (the skeleton
        // refuses them first).
        let flat = CmpFlat { ops: Vec::new() };
        assert!(super::cmp_entry_static(&flat, &Value::Nil, 9, &mut [None; 8], &[], &[]).is_none());
        let cmp = CmpT::Cmp {
            op: CmpKind::Eq,
            a: CmpOpnd::Part(0),
            b: CmpOpnd::Part(1),
        };
        assert!(super::cmp_flatten(&cmp, &mut Vec::new(), 33).is_none());
        let local = Expr::Local(0);
        let g = Expr::Local(1);
        // `(let [g A] (if g g B))` is the or shape, never `and`.
        assert!(
            super::cmp_and_shape(&Expr::Let {
                bindings: vec![(Pattern::Symbol("g".to_string()), local.clone())],
                body: vec![Expr::If {
                    test: Box::new(g.clone()),
                    then: Box::new(g.clone()),
                    els: Box::new(local.clone()),
                }],
            })
            .is_none()
        );
    }

    #[test]
    fn fused_call_declines_reuse_their_evaluated_inputs_277() {
        // A fused call that declines after evaluating its inputs
        // runs the ordinary call over those values: a last-use
        // local it moved out stays the value (never nil), and a
        // computed input evaluates once.
        let mut eval = crate::boot();
        eval.eval_source(
            r#"(do
                 (defn pfx [tlb idx lv] (some (fn [[vpns _]] (= (subvec vpns 0 lv) (subvec idx 0 lv))) tlb))
                 (defn pfx2 [tlb idx a b] (some (fn [[vpns _]] (= (subvec vpns 0 a) (subvec idx 0 b))) tlb))
                 (defn kv [coll x] (some (fn [[k v]] (when (= (:id v) x) k)) coll))
                 (defn mstr [coll] (mapv (fn [[k v]] (str k " " (:s v))) coll))
                 (defn ur [a0 b0 idxs nt va vb]
                   (reduce (fn [[a b] r] (if (pos? (compare nt (nth b r))) [(assoc a r va) (assoc b r vb)] [a b]))
                           [a0 b0] idxs))
                 (def evals (atom 0))
                 (defn counted [x] (swap! evals inc) x)
                 (defn pfxc [tlb idx lv] (some (fn [[vpns _]] (= (subvec vpns 0 lv) (subvec idx 0 lv))) (counted tlb)))
                 (defn kvc [coll x] (some (fn [[k v]] (when (= (:id v) x) k)) (counted coll))))"#,
        )
        .unwrap();
        for (src, want) in [
            (
                "(try (pfx [[[1 2] 0]] (list 1 2) 1) (catch Exception e (str (type e))))",
                "\"class java.lang.ClassCastException\"",
            ),
            ("(pfx [[[1 2] 0]] [1 9] 1)", "true"),
            (
                "(try (pfx2 [[[1 2] 0]] [1] 1 2) (catch Exception e (str (type e))))",
                "\"class java.lang.IndexOutOfBoundsException\"",
            ),
            ("(pfx2 [[[1 2] 0]] [1 2] 1 2)", "nil"),
            ("(pfx2 [] [1] 1 2)", "nil"),
            ("(kv [[:a {:id 1}] [:b {:id 2}]] 2)", ":b"),
            ("(kv {:a 5 :b {:id 2}} 2)", ":b"),
            ("(mstr [[1 {:s \"a\"}]])", "[\"1 a\"]"),
            ("(mstr {1 5 2 {:s \"b\"}})", "[\"1 \" \"2 b\"]"),
            ("(ur {} [0 0] [1] 5 :x 9)", "[{1 :x} [0 9]]"),
            (
                "(do (reset! evals 0) [(pfxc [] \"ab\" 1) @evals])",
                "[nil 1]",
            ),
            (
                "(do (reset! evals 0) [(kvc {:a 5 :b {:id 2}} 2) @evals])",
                "[:b 1]",
            ),
        ] {
            let out = eval.eval_source(&format!("(pr-str {src})")).expect(src);
            let got = crate::ns::str_of(out.last().expect(src));
            assert_eq!(got, want, "{src}");
        }
    }

    #[test]
    fn fused_calls_and_kernels_keep_clojure_answers_277() {
        // A fused call's predicate may read the input local (it
        // was captured before the input, in source order), so the
        // input stays in its register. Prefix entries destructure
        // like `nth` with a nil default, and a matrix row keeps its
        // items past the loop's bound. (Found by the kernel mutant
        // tests in `aot_kern`.)
        let mut eval = crate::boot();
        eval.eval_source(
            r#"(do
                 (defn kv [m] (some (fn [[k v]] (when (= (:a v) m) k)) m))
                 (defn ms [m] (mapv (fn [[k v]] (str k m)) m))
                 (defn hit [tlb idx lv] (some (fn [[vpns _]] (= (subvec vpns 0 tlb) (subvec idx 0 lv))) tlb))
                 (defn pfx [tlb idx lv] (some (fn [[vpns _]] (= (subvec vpns 0 lv) (subvec idx 0 lv))) tlb))
                 (defn mrow [a i k f] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f)))))))
                 (defn mrowj [a i k] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) j)))))))
                 (defn mrowr [a i k f] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) (count r))))))))
                 (defn mrowseed [i k f] (loop [j 0 r [[1.0 2.0] [3.0 4.0] [j j]]] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f)))))))
                 (defn bfsq [adj q0] (loop [q q0 d (vec (repeat (inc (count q)) -1))] (if (empty? q) d (let [u (peek q) [q2 d2] (reduce (fn [[rq rd] w] (if (neg? (nth rd w)) [(conj rq w) (assoc rd w (inc (nth rd u)))] [rq rd])) [(pop q) d] (nth adj u))] (recur q2 d2))))))"#,
        )
        .unwrap();
        for (src, want) in [
            ("(kv {:x {:b 1}})", "nil"),
            ("(ms {:x 1})", "[\":x{:x 1}\"]"),
            (
                "(try (hit {[1 2 3] :a} [4 5 9] 2) (catch Exception e (str (type e))))",
                "\"class java.lang.ClassCastException\"",
            ),
            ("(pfx [[[4 5]]] [4 5 9] 2)", "true"),
            ("(pfx (list (list [4 5] 0)) [4 5 9] 2)", "true"),
            (
                "(try (pfx [\"ab\"] [\\a 5] 1) (catch Exception e (str (type e))))",
                "\"class java.lang.ClassCastException\"",
            ),
            (
                "(try (pfx [4 5 9] [4 5 9] 2) (catch Exception e (str (type e))))",
                "\"class java.lang.UnsupportedOperationException\"",
            ),
            (
                "(mrow [[1.0 2.0 nil] [3.0 4.0]] 0 1 10.0)",
                "[[31.0 42.0 nil] [3.0 4.0]]",
            ),
            (
                "(mrow [[1.0 2.0 7.0] [3.0 4.0]] 0 1 10.0)",
                "[[31.0 42.0 7.0] [3.0 4.0]]",
            ),
            (
                "(mrow [[1.0 2.0] [3.0 4.0]] 0 1 10.0)",
                "[[31.0 42.0] [3.0 4.0]]",
            ),
            // Operands or inits reading the loop's own locals
            // compile the ordinary loop (they crashed the compiler).
            ("(mrowj [[1.0 2.0] [3.0 4.0]] 0 1)", "[[1.0 6.0] [3.0 4.0]]"),
            (
                "(mrowr [[1.0 2.0] [3.0 4.0]] 0 1 10.0)",
                "[[7.0 10.0] [3.0 4.0]]",
            ),
            ("(mrowseed 2 0 10.0)", "[[1.0 2.0] [3.0 4.0] [10.0 20.0]]"),
            (
                "(bfsq [[1] [0]] (conj clojure.lang.PersistentQueue/EMPTY 0))",
                "[1 0]",
            ),
        ] {
            let out = eval.eval_source(&format!("(pr-str {src})")).expect(src);
            let got = crate::ns::str_of(out.last().expect(src));
            assert_eq!(got, want, "{src}");
        }
    }

    #[test]
    fn compare_nth_vector_test_matches_fallback() {
        let mut eval = crate::boot();
        eval.eval_source(
            "(do (defn compare-nth-left [target i other] \
                        (if (pos? (compare (nth target i) other)) :yes :no)) \
                 (defn compare-nth-right [other target i] \
                        (if (pos? (compare other (nth target i))) :yes :no)) \
                 (defn compare-nth-both [left i right j] \
                        (if (pos? (compare (nth left i) (nth right j))) :yes :no)) \
                 (def compare-nth-old-pos pos?) \
                 (def compare-nth-old-compare compare) \
                 (def compare-nth-old-nth nth))",
        )
        .unwrap();
        for src in [
            "(= (compare-nth-left [[1 2] [2 3]] 1 [2 2]) :yes)",
            "(= (compare-nth-left [[1 2] [2 3]] 1 [2 3]) :no)",
            "(= (compare-nth-right [2 2] [[1 2] [2 3]] 1) :no)",
            "(= (compare-nth-both [[1] [3]] 1 [[2] [4]] 0) :yes)",
            "(= (compare-nth-right [0] (list [1]) 0) :no)",
            "(= (compare-nth-both (list [2]) 0 [[1]] 0) :yes)",
            "(= (compare-nth-both [[2]] 0 (list [1]) 0) :yes)",
            "(= (try (compare-nth-left [[1]] 3 [2]) \
                     (catch Exception _ :error)) \
               (try (with-redefs [nth (fn [coll index] (compare-nth-old-nth coll index))] \
                      (compare-nth-left [[1]] 3 [2])) \
                    (catch Exception _ :error)))",
            "(= (compare-nth-left (list [1]) 0 [0]) :yes)",
            "(= (with-redefs [compare (fn [_ _] -1)] \
                   (compare-nth-left [[1]] 0 [0])) :no)",
            "(= (with-redefs [pos? (fn [_] false)] \
                   (compare-nth-left [[1]] 0 [0])) :no)",
            "(= (with-redefs [nth (fn [_ _] [0])] \
                   (compare-nth-left [[1]] 0 [0])) :no)",
            "(= (try (compare-nth-left [[1]] :bad [2]) \
                     (catch Exception _ :error)) \
               (try (with-redefs [nth (fn [coll index] (compare-nth-old-nth coll index))] \
                      (compare-nth-left [[1]] :bad [2])) \
                    (catch Exception _ :error)))",
            "(= (try (compare-nth-left [[1]] 0 :bad) \
                     (catch Exception _ :error)) \
               (try (with-redefs [compare (fn [a b] (compare-nth-old-compare a b))] \
                      (compare-nth-left [[1]] 0 :bad)) \
                    (catch Exception _ :error)))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn compare_reads_accepts_two_direct_values() {
        let mut regs = [Value::Int(1), Value::Int(2)];
        let frame = super::Frame {
            regs: &mut regs,
            up: &[],
            rec: &[],
        };
        let left = super::CompareRead::Value(crate::vm_ops::InPlace::Reg(0));
        let right = super::CompareRead::Value(crate::vm_ops::InPlace::Reg(1));
        assert_eq!(
            super::compare_reads(&left, &right, &frame)
                .expect("direct values")
                .expect("numeric compare"),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn vector_nth_peek_gt_test_matches_fallback() {
        let mut eval = crate::boot();
        eval.eval_source(
            "(do (defn vector-nth-peek-gt [target stack rhs] \
                        (if (> (nth target (peek stack)) rhs) :yes :no)))",
        )
        .unwrap();
        for src in [
            "(= (vector-nth-peek-gt [1 3 2] [0 1] 2) :yes)",
            "(= (vector-nth-peek-gt (subvec [1 3 2] 0 3) [0 1] 2) :yes)",
            "(= (vector-nth-peek-gt [1 3 2] (subvec [0 1] 0 2) 2) :yes)",
            "(= (vector-nth-peek-gt [1 3 2] [0 1] 4) :no)",
            "(= (vector-nth-peek-gt [1 3] (list 1) 2) :yes)",
            "(= (vector-nth-peek-gt [1 3] [1] 2.0) :yes)",
            "(= (vector-nth-peek-gt (list 3) [0] 2) :yes)",
            "(= (vector-nth-peek-gt [1.5] [0] 1) :yes)",
            "(= (try (vector-nth-peek-gt [1] [] 0) (catch Exception _ :error)) :error)",
            "(= (try (vector-nth-peek-gt [1] [8] 0) (catch Exception _ :error)) :error)",
            "(= (try (vector-nth-peek-gt [1] [2147483648] 0) \
                    (catch Exception _ :error)) :error)",
            "(= (try (vector-nth-peek-gt (subvec [1] 0 1) [8] 0) \
                    (catch Exception _ :error)) :error)",
            "(= (with-redefs [> (fn [_ _] false)] \
                   (vector-nth-peek-gt [1 3] [1] 2)) :no)",
            "(= (with-redefs [nth (fn [_ _] 0)] \
                   (vector-nth-peek-gt [1 3] [1] 2)) :no)",
            "(= (with-redefs [peek (fn [_] 0)] \
                   (vector-nth-peek-gt [1 3] [1] 2)) :no)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn some_map_kv_searches_maps_borrowed() {
        // `(some (fn [[k v]] (when (= (:kw v) x) k)) m)` walks
        // the map in order without allocating entries.
        let mut eval = crate::boot();
        let before = super::SOME_MAP_KV_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) {1 {:state "BG"} 2 {:state "FG"}}) 2)"#,
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) {1 {:state "BG"}}) nil)"#,
            r#"(= (some (fn [[k v]] (when (= "FG" (:state v)) k)) {1 {:state "FG"}}) 1)"#,
            r#"(= (let [pid 7] (some (fn [[k v]] (when (= (:pid v) pid) k)) {1 {:pid 5} 2 {:pid 7}})) 2)"#,
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) (sorted-map 2 {:state "FG"} 1 {:state "FG"})) 1)"#,
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) {}) nil)"#,
            r#"(= (some (fn [[k v]] (when (= (:n v) 1) k)) {1 {:n 1.0}}) nil)"#,
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) {1 {:other 2}}) nil)"#,
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) {1 nil 2 {:state "FG"}}) 2)"#,
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) {1 [1 2] 2 {:state "FG"}}) 2)"#,
            r#"(= (some (fn [[k v]] (when (= (:state v) "FG") k)) [[1 {:state "FG"}]]) 1)"#,
            r#"(= (with-redefs [= (fn [& xs] :v)] (some (fn [[k v]] (when (= (:state v) "FG") k)) {1 {:state "FG"}})) 1)"#,
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::SOME_MAP_KV_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "some-map-kv shape never fused");
    }

    #[test]
    fn some_map_kv_shapes_and_scalars_277() {
        // Near-miss branches and keyword targets decline; fused
        // walks compare every same-variant scalar pair.
        let mut eval = crate::boot();
        for src in [
            // A bare-`if` return fuses; exotic branches decline.
            r#"(= (some (fn [[k v]] (if (= (:s v) 1) k nil)) {1 {:s 1}}) 1)"#,
            r#"(= (some (fn [[k v]] (if (= (:s v) 1) 42 nil)) {1 {:s 1}}) 42)"#,
            r#"(= (some (fn [[k v]] (if (= (:s v) 1) k 42)) {1 {:s 1}}) 1)"#,
            r#"(= (some (fn [[k v]] (if k k nil)) {1 {:s 1}}) 1)"#,
            r#"(= (some (fn [[k v]] (if (nil? v) k nil)) {1 {:s 1}}) nil)"#,
            r#"(= (some (fn [[k v]] (if (= (:s v) 1 2) k nil)) {1 {:s 1}}) nil)"#,
            // Keyword targets: heads, arities, and slots.
            r#"(= (some (fn [[k v]] (when (= (v :s) 1) k)) {1 {:s 1}}) 1)"#,
            r#"(= (some (fn [[k v]] (when (= (:s v :dflt) 1) k)) {1 {:s 1}}) 1)"#,
            r#"(= (some (fn [[k v]] (when (= (:s 42) 1) k)) {1 {:s 1}}) nil)"#,
            r#"(= (some (fn [[k v]] (when (= (:s k) 1) k)) {1 {:s 1}}) nil)"#,
            // Multi-arity preds decline.
            r#"(= (some (fn ([[k v]] (= (:s v) 1)) ([x y] x)) {1 {:s 1}}) true)"#,
            // Same-variant scalars compare inline.
            r#"(= (some (fn [[k v]] (when (= (:n v) 1.5) k)) {1 {:n 1.5}}) 1)"#,
            r#"(= (some (fn [[k v]] (when (= (:b v) true) k)) {1 {:b true}}) 1)"#,
            r#"(= (some (fn [[k v]] (when (= (:c v) \a) k)) {1 {:c \a}}) 1)"#,
            r#"(= (some (fn [[k v]] (when (= (:k v) :yes) k)) {1 {:k :yes}}) 1)"#,
            r#"(= (let [s 'yes] (some (fn [[k v]] (when (= (:s v) s) k)) {1 {:s 'yes}})) 1)"#,
            r#"(= (some (fn [[k v]] (when (= (:m v) nil) k)) {1 {}}) 1)"#,
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn some_compare_misses_and_throws_277() {
        // A fused map walk with no hit answers nil; entry errors
        // fail the force through map and seq walks alike.
        let mut eval = crate::boot();
        assert_eq!(
            eval.eval_source("(= (some (fn [[a b]] (= a :y)) {:x [1 2]}) nil)")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        assert!(
            eval.eval_source("(some (fn [[a b c]] (= a :x)) {:x [1]})")
                .is_err()
        );
        assert!(
            eval.eval_source("(some (fn [[a b c]] (= a 0)) '([0 1]))")
                .is_err()
        );
    }

    #[test]
    fn mapv_map_str_builds_rows_borrowed() {
        // `(mapv (fn [[k v]] (str part ...)) m)` walks the map in
        // order without allocating entries.
        let mut eval = crate::boot();
        let before = super::MAPV_MAP_STR_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            r#"(= (mapv (fn [[k v]] (str k " " (:s v))) {1 {:s "a"}}) ["1 a"])"#,
            r#"(= (mapv (fn [[k v]] (str k " " (:s v))) (sorted-map 2 {:s "b"} 1 {:s "a"})) ["1 a" "2 b"])"#,
            r#"(= (mapv (fn [[k v]] (str k v)) {1 2}) ["12"])"#,
            r#"(= (let [sep ","] (mapv (fn [[k v]] (str k sep v)) {1 2})) ["1,2"])"#,
            r#"(= (mapv (fn [[k v]] (str k " " (:s v))) {1 {}}) ["1 "])"#,
            r#"(= (mapv (fn [[k v]] (str k " " (:s v))) {1 nil}) ["1 "])"#,
            r#"(= (mapv (fn [[k v]] (str k " " (:s v))) {1 [1]}) ["1 "])"#,
            r#"(= (mapv (fn [[k v]] (str k " " (:s v))) [[1 {:s "a"}]]) ["1 a"])"#,
            r#"(= (mapv (fn [[k v]] (str k " " (:s v))) {}) [])"#,
            r#"(= (mapv (fn [[k v]] (str k :a v nil)) {1 2}) ["1:a2"])"#,
            r#"(= (with-redefs [str (fn [& xs] "R")] (mapv (fn [[k v]] (str k (:s v))) {1 {:s "a"}})) ["R"])"#,
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::MAPV_MAP_STR_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "mapv-map-str shape never fused");
    }

    #[test]
    fn table_probes_scan_without_building() {
        // A let building a geometric table only to probe it scans
        // the progression per probe instead.
        let mut eval = crate::boot();
        let before = super::TABLE_PROBES_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur) sub 0] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            "(= (let [q 5 gamma 4 p 11 hi 9 e 2 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table (if (= k 0) 9 4))] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 8)",
            "(= (let [q 5 gamma 4 p 11 hi 9 e 0 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 7 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi dk) hcur qk))))) 7)",
            "(= (let [q 3 gamma 2 p 7 hi 2 e 9 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi dk) hcur qk))))) 9)",
            "(= (let [q 2 gamma 2 p 100 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table 99)] (recur (inc k) (+ xi 100) hcur qk))))) 100)",
            "(= (let [q 3 gamma 1 p 100 hi 1 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) dk hcur qk))))) 2)",
            "(= (with-redefs [assoc (fn [m k v] :v)] (let [q 2 gamma 2 p 100 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk)))))) 5)",
            "(= (with-redefs [* (fn [& xs] 7)] (let [q 3 gamma 2 p 100 hi 7 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) dk hcur qk)))))) 2)",
            "(= (let [q 0 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 42) hcur qk))))) 42)",
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j)))) zzz (count table)] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk) zzz) hcur qk))))) 8)",
            "(= (let [table (loop [j 0 cur 1 t {}] (if (>= j 5) t (recur (inc j) (rem (* cur 4) 11) (assoc t cur j)))) z 5] (loop [k 0 xi 0 hcur 9 qk 1] (if (>= k 1) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk) z) hcur qk))))) 8)",
            "(= (let [log (atom [])] [(let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table (do (swap! log conj k) hcur))] (recur (inc k) dk hcur qk))))) @log]) [3 [0]])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::TABLE_PROBES_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "table-probes shape never fused");
    }

    #[test]
    fn matrix_row_folds_lup_steps() {
        // `(loop [j r] (if (>= j m) r (recur (inc j) (assoc-in
        // r [i j] (op a (op2 b f))))))` recomputes one row over
        // flat buffers; near-misses and exotic inputs run the
        // ordinary loop with the same values.
        let mut eval = crate::boot();
        let before = super::MAT_ROW_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            // Match: self sources read the seed row.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f))))))) [[31.0 42.0] [3.0 4.0]])",
            // Match: outer source rows.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] b1 [[10.0 20.0] [30.0 40.0]] b2 [[1.0 1.0] [1.0 1.0]] i 0 k 1 f 2.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth b1 i) j) (* (nth (nth b2 k) j) f))))))) [[12.0 22.0] [3.0 4.0]])",
            // Match: integer rows decline the kernel, run plain.
            "(= (let [a [[1 2] [3 4]] i 0 k 1 f 10] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f))))))) [[31 42] [3 4]])",
            // Match: subtract and divide steps.
            "(= (let [a [[31.0 42.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (- (nth (nth r i) j) (* (nth (nth r k) j) f))))))) [[1.0 2.0] [3.0 4.0]])",
            "(= (let [a [[11.0 21.0] [3.0 4.0]] i 0 k 1 f 4.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (/ (nth (nth r k) j) f))))))) [[11.75 22.0] [3.0 4.0]])",
            // Match: factor-first divide and nested subtract.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 12.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (/ f (nth (nth r k) j)))))))) [[5.0 5.0] [3.0 4.0]])",
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (- (nth (nth r k) j) f))))))) [[-6.0 -4.0] [3.0 4.0]])",
            // Decline: destructured counter.
            "(= (loop [[x] [0] r [[1.0]]] (if (>= x 1) r (recur [(inc x)] r))) [[1.0]])",
            // Decline: counter seeds from a local.
            "(= (let [k 0 a [[1.0 2.0] [3.0 4.0]]] (loop [j k r a] (if (>= j 2) r (recur (inc j) (assoc-in r [0 j] 9.0))))) [[9.0 9.0] [3.0 4.0]])",
            // Decline: test compares the wrong slot.
            "(= (let [k 5 a [[1.0]]] (loop [j 0 r a] (if (>= k 2) r (recur (inc j) r)))) [[1.0]])",
            // Decline: exit answers the counter.
            "(= (let [a [[1.0]]] (loop [j 0 r a] (if (>= j 2) j (recur (inc j) r)))) 2)",
            // Decline: else keeps instead of recurring.
            "(= (let [a [[1.0]]] (loop [j 0 r a] (if (>= j 2) r r))) [[1.0]])",
            // Decline: value reads another row.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r k) j) (* (nth (nth r k) j) f))))))) [[33.0 44.0] [3.0 4.0]])",
            // Decline: value reads a fixed column.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) k) (* (nth (nth r k) j) f))))))) [[32.0 42.0] [3.0 4.0]])",
            // Decline: path reads the counter row.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [j j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f))))))) [[31.0 2.0] [3.0 42.0]])",
            // Decline: factor reads the counter.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) j))))))) [[1.0 6.0] [3.0 4.0]])",
            // Decline: assoc targets another matrix.
            "(= (let [a [[1.0]] q [[2.0]]] (loop [j 0 r a] (if (>= j 1) r (recur (inc j) (assoc-in q [0 j] 9.0))))) [[9.0]])",
            // Decline: path holds one index.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i] (+ j 100.0)))))) [101.0 [3.0 4.0]])",
            // Decline: path writes another column.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i k] (+ (nth (nth r i) j) (* (nth (nth r k) j) f))))))) [[1.0 71.0] [3.0 4.0]])",
            // Decline: value is a literal.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] 5.0))))) [[5.0 5.0] [3.0 4.0]])",
            // Decline: value calls with one arg.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j))))))) [[1.0 2.0] [3.0 4.0]])",
            // Decline: value adds a literal.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) 5)))))) [[6.0 7.0] [3.0 4.0]])",
            // Decline: inner op takes one arg.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r i) j)))))))) [[2.0 4.0] [3.0 4.0]])",
            // Decline: factor computes.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) (+ f 1)))))))) [[34.0 46.0] [3.0 4.0]])",
            // Decline: outer op rems.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (rem (nth (nth r i) j) (* (nth (nth r k) j) f))))))) [[1.0 2.0] [3.0 4.0]])",
            // Decline: path reads the counter row over itself.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [j j] (+ (nth (nth r j) j) (* (nth (nth r k) j) f))))))) [[31.0 2.0] [3.0 44.0]])",
            // Decline: two-form body.
            "(= (let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] j (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f))))))) [[31.0 42.0] [3.0 4.0]])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Exotic bounds seed the ordinary loop; a scalar path
        // errors like the source call.
        for src in [
            "(let [a [[1.0 2.0] [3.0 4.0]] m \"x\" i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j m) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f)))))))",
            "(let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f 10.0] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth j i) j) (* (nth (nth r k) j) f)))))))",
            "(let [a [[1.0 2.0] [3.0 4.0]] i 0 k 1 f \"x\"] (loop [j 0 r a] (if (>= j 2) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f)))))))",
            "(let [a [[1.0]]] (loop [j 0 r a] (if (>= j 1) r (recur (inc j) (assoc-in r 0 9.0)))))",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
        // A rebound `>=` over a fused site runs the ordinary loop.
        eval.eval_source("(def geop >=)").unwrap();
        eval.eval_source("(defn mrow [a i k f m] (loop [j 0 r a] (if (>= j m) r (recur (inc j) (assoc-in r [i j] (+ (nth (nth r i) j) (* (nth (nth r k) j) f)))))))")
            .unwrap();
        assert_eq!(
            eval.eval_source("(= (with-redefs [>= (fn [a b] (geop a b))] (mrow [[1.0 2.0] [3.0 4.0]] 0 1 10.0 2)) [[31.0 42.0] [3.0 4.0]])")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        let after = super::MAT_ROW_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "matrix-row shape never fused");
    }

    #[test]
    fn table_probes_decline_near_misses() {
        // Near-miss lets decline every matcher arm and run
        // ordinarily; exotic integers take the seeded road.
        let mut eval = crate::boot();
        for src in [
            // Digit body holds two forms.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] k (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Digit test is a local.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if qk xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 0)",
            // Digit test is `>`.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (> k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 18)",
            // Digit test compares a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= 9 e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 0)",
            // Digit test compares the wrong slot.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= xi e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Digit recur sits in the then branch.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q))) xi))) 0)",
            // Digit branches hold no let.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi 42))) 42)",
            // Probe let destructures.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [[x] [1]] (recur (inc k) (+ xi x 4) hcur qk))))) 5)",
            // Probe let holds two forms.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] dk (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Probe let holds two probes.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur) dk2 (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Probe sibling reads with a default.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur) x (get table hcur :nf)] (recur (inc k) (+ xi (* dk qk) x) hcur (* qk q)))))) 6)",
            // Probe reads a scalar binding.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get hi hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table loop binds two vars.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 t {}] (if (>= j q) t (recur (inc j) (assoc t j j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table acc starts scalar.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t 0] (if (>= j q) t (recur (inc j) (inc cur) (inc t))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table acc starts non-empty.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {1 2}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Table loop holds two forms.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] j (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Table test is a local.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if j t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table test is `>`.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (> j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Table test compares a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= 9 q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table test compares the wrong slot.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= cur q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table recur sits in the then branch.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) (recur (inc j) (rem (* cur gamma) p) (assoc t cur j)) t))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table branches hold no recur.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t t))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Counter step is a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur 9 (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Counter step adds.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (+ j 9) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Counter step incs a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc 9) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Counter step incs the wrong slot.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc cur) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Cur step is a local.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) cur (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Cur step quots.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (quot (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Cur step rems a local.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem cur p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Cur step adds inside rem.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (+ cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Cur step scales a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* 1 gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Cur step scales the wrong slot.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* j gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table step is a local.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) t)))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table step dissocs.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (dissoc t cur))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table step assocs a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur 0))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table step swaps key and value.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t j cur))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table term is a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) {} (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Digit seed reads the table.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi (count table) hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 8)",
            // Probe key reads the table.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table (count table))] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 2)",
            // Probe sibling reads the table.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur) sub (count table)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 3)",
            // Recur arg reads the table.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk (count table))))))) 3)",
            // Digit term is a literal.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) 42 (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 42)",
            // Digit term answers the counter.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) k (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))) 1)",
            // Probe key misses every row.
            "(= (let [q 2 gamma 2 p 100 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table :k)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Table term answers the counter.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) j (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
            // Probe reads a digit var.
            "(= (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get k hcur)] (recur (inc k) (+ xi 5) hcur qk))))) 5)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Exotic integers take the seeded road (running the table
        // init, then the digit loop ordinarily).
        for src in [
            // Non-integer bound.
            "(let [q 5 gamma 4 p 11 hi 9 e nil table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk)))))",
            // Non-integer counter seed.
            "(let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k \"x\" xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk)))))",
            // Zero modulus (the build throws like the source).
            "(let [q 5 gamma 4 p 0 hi 9 e 1 table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk)))))",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
        // An overflowing seed throws exactly like the source
        // (agreeing with forced ordinary proves the seeded road).
        eval.eval_source("(def remop rem)").unwrap();
        assert_eq!(
            eval.eval_source("(= (try (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 4611686018427387904 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk))))) (catch ArithmeticException e :over)) (try (with-redefs [rem (fn [a b] (remop a b))] (let [q 5 gamma 4 p 11 hi 9 e 1 table (loop [j 0 cur 4611686018427387904 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi 5) hcur qk)))))) (catch ArithmeticException e :over)))")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        // A rebound rem misses the fused sites: the call compiled
        // fused runs the ordinary code instead.
        eval.eval_source("(defn pb2 [q gamma p hi e] (let [table (loop [j 0 cur 1 t {}] (if (>= j q) t (recur (inc j) (rem (* cur gamma) p) (assoc t cur j))))] (loop [k 0 xi 0 hcur hi qk 1] (if (>= k e) xi (let [dk (get table hcur)] (recur (inc k) (+ xi (* dk qk)) hcur (* qk q)))))))")
            .unwrap();
        assert_eq!(
            eval.eval_source("(= (with-redefs [rem (fn [a b] (remop a b))] (pb2 5 4 11 9 1)) 3)")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
    }

    #[test]
    fn memo_rec_memoizes_pure_recursion() {
        // Branching pure recursion memoizes by params; impure
        // shapes run ordinarily.
        let mut eval = crate::boot();
        let before = super::MEMO_REC_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            "(= (do (defn mfib [n] (if (< n 2) n (+ (mfib (dec n)) (mfib (- n 2))))) (mfib 20)) 6765)",
            "(= (do (defn mhn [k s d a] (if (zero? k) [] (concat (mhn (dec k) s a d) [(str s d)] (mhn (dec k) a d s)))) (count (mhn 3 \"A\" \"C\" \"B\"))) 7)",
            "(= (do (defn mlin [n] (if (zero? n) 0 (+ 1 (mlin (dec n))))) (mlin 100)) 100)",
            "(= (do (def a (atom [])) (defn meff [n] (if (zero? n) 0 (do (swap! a conj n) (+ (meff (dec n)) (meff (dec n)))))) [(meff 3) (sort @a)]) [0 [1 1 1 1 2 2 3]])",
            "(= (do (defn mhelp2 [x] (* x 2)) (defn mhelp [n] (if (zero? n) 0 (+ (mhelp2 n) (mhelp (dec n))))) (mhelp 5)) 30)",
            "(= (do (defn mtrans [t n] (if (zero? n) (count t) (+ (mtrans t (dec n)) (mtrans t (dec n))))) (mtrans (transient [1 2]) 3)) 16)",
            "(= (do (defn mreb [n] (if (zero? n) 0 (+ (mreb (dec n)) (mreb (dec n))))) (with-redefs [mreb (fn [n] 100)] (mreb 5))) 100)",
            "(= (do (defn mcap [n] (if (zero? n) 0 (+ (mcap (dec n)) (mcap (dec n))))) (def mcap-orig mcap) (with-redefs [mcap (fn [n] 100)] (mcap-orig 3))) 200)",
            "(= (do (defn mmulti ([n] (mmulti n 0)) ([n m] (if (zero? n) m (+ (mmulti (dec n) m) (mmulti (dec n) m))))) (mmulti 3)) 0)",
            "(= (do (defn mmapf [n] (if (zero? n) [] (map mmapf [(dec n) (dec n)]))) (mmapf 2)) [[[] []] [[] []]])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Division by zero throws without poisoning later calls.
        assert!(eval
            .eval_source("(do (defn mdiv [n] (if (zero? n) (quot 1 0) (+ (mdiv (dec n)) (mdiv (dec n))))) (mdiv 0))")
            .is_err());
        assert!(eval
            .eval_source("(do (defn mdiv2 [n] (if (zero? n) (quot 1 0) (+ (mdiv2 (dec n)) (mdiv2 (dec n))))) (mdiv2 1))")
            .is_err());
        // A closure over enclosing state runs ordinarily.
        eval.eval_source(
            "(let [c 10] (defn mclo [n] (if (zero? n) c (+ (mclo (dec n)) (mclo (dec n))))))",
        )
        .unwrap();
        assert_eq!(
            eval.eval_source("(mclo 3)").unwrap().last(),
            Some(&Value::Int(80)),
        );
        let after = super::MEMO_REC_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "memo-rec shape never fused");
    }

    #[test]
    fn nq_backtracker_searches_natively() {
        // The classic shape counts known solutions; swapped
        // branches, extra guards, seeds, and edges match ordinary
        // (forced via `with-redefs`, which misses the fused sites).
        let mut eval = crate::boot();
        let before = super::NQ_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::NQ_RAN.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            "(= (do (defn nq8 [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c) (contains? c2 (+ r c)) (contains? c3 (- r c))) [] (nq8 n (inc r) (conj cur c) (conj c1 c) (conj c2 (+ r c)) (conj c3 (- r c))))) (range n)))) (count (nq8 8 0 [] #{} #{} #{}))) 92)",
            "(= (do (defn nq4 [n r cur c1 c2 c3] (if (= n r) [cur] (mapcat (fn [c] (if (or (contains? c1 c) (contains? c2 (+ r c)) (contains? c3 (- r c))) [] (nq4 n (inc r) (conj cur c) (conj c1 c) (conj c2 (+ r c)) (conj c3 (- r c))))) (range n)))) [(count (nq4 4 0 [] #{} #{} #{})) (first (nq4 4 0 [] #{} #{} #{}))]) [2 [1 3 0 2]])",
            "(= (do (defn nq0 [n r cur c1 c2 c3] (if (= r n) (mapcat (fn [c] (if (or (contains? c1 c)) [] (nq0 n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)) [cur])) [(count (nq0 3 0 [] #{} #{} #{})) (nq0 0 0 [9] #{} #{} #{})]) [1 ()])",
            "(= (do (defn nqsw [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c)) (nqsw n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)) [])) (range n)))) (def orig-contains contains?) [(vec (nqsw 3 0 [] #{0} #{} #{})) (vec (with-redefs [contains? (fn [s k] (orig-contains s k))] (nqsw 3 0 [] #{0} #{} #{})))]) [[[0 0 0]] [[0 0 0]]])",
            "(= (do (defn nqmu [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c) (contains? c1 (+ c 100)) (contains? c2 (+ r c)) (contains? c3 (- r c))) [] (nqmu n (inc r) (conj cur c) (conj c1 c) (conj c2 (+ r c)) (conj c3 (- r c))))) (range n)))) (def oc contains?) (= (nqmu 6 0 [] #{} #{} #{}) (with-redefs [contains? (fn [s k] (oc s k))] (nqmu 6 0 [] #{} #{} #{})))) true)",
            "(= (do (defn nq5g [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c) (contains? c1 (+ c 100)) (contains? c2 (+ r c)) (contains? c3 (- r c)) (contains? c3 (- c 100))) [] (nq5g n (inc r) (conj cur c) (conj c1 c) (conj c2 (+ r c)) (conj c3 (- r c))))) (range n)))) (count (nq5g 4 0 [] #{} #{} #{}))) 2)",
            "(= (do (defn nqse [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c) (contains? c2 (+ r c)) (contains? c3 (- r c))) [] (nqse n (inc r) (conj cur c) (conj c1 c) (conj c2 (+ r c)) (conj c3 (- r c))))) (range n)))) (def oc2 contains?) (= (nqse 4 1 [1] #{1 \"x\" 1000} #{1} #{-1}) (with-redefs [contains? (fn [s k] (oc2 s k))] (nqse 4 1 [1] #{1 \"x\" 1000} #{1} #{-1})))) true)",
            "(= (do (defn nqst [n r cur c1 c2 c3] (if (= r n) [(str cur)] (mapcat (fn [c] (if (or (contains? c1 c) (contains? c2 (+ r c)) (contains? c3 (- r c))) [] (nqst n (inc r) (conj cur c) (conj c1 c) (conj c2 (+ r c)) (conj c3 (- r c))))) (range n)))) (def oc3 contains?) (= (nqst 5 0 [] #{} #{} #{}) (with-redefs [contains? (fn [s k] (oc3 s k))] (nqst 5 0 [] #{} #{} #{})))) true)",
            "(= (do (defn nqpa [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c)) [] (nqpa n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)))) (seq? (nqpa 4 5 [] #{} #{} #{}))) true)",
            "(= (do (defn nqnr [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c)) [] (nqnr n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)))) [(seq? (nqnr 4 \"r\" [] #{} #{} #{})) (seq? (nqnr 4 0 '(0) #{} #{} #{})) (seq? (nqnr 4 0 [] [] #{} #{})) (seq? (nqnr 4 0 [] #{} [] #{})) (seq? (nqnr 4 0 [] #{} #{} []))]) [true true true true true])",
            "(= (do (defn nqid [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c)) [] (nqid n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)))) (def nqid-orig nqid) (defn nqid [n r cur c1 c2 c3] (if (= r n) [:new] [])) (empty? (nqid-orig 4 0 [] #{} #{} #{}))) true)",
            "(= (do (defn nqem [n r cur c1 c2 c3] (if (= r n) [] (mapcat (fn [c] (if (or (contains? c1 c)) [] (nqem n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)))) (def oc4 contains?) [(count (nqem 2 0 [] #{} #{} #{})) (count (with-redefs [contains? (fn [s k] (oc4 s k))] (nqem 2 0 [] #{} #{} #{})))]) [0 0])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // A non-int `n` throws from `(range n)` on the ordinary road.
        assert!(eval
            .eval_source("(do (defn nqnn [n r cur c1 c2 c3] (if (= r n) [cur] (mapcat (fn [c] (if (or (contains? c1 c)) [] (nqnn n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)))) (nqnn \"x\" 0 [] #{} #{} #{}))")
            .is_err());
        // A throwing base fails each force (the cursor never
        // advances past the failing column).
        eval.eval_source("(do (defn nqth [n r cur c1 c2 c3] (if (= r n) (quot 1 (first cur)) (mapcat (fn [c] (if (or (contains? c1 c)) [] (nqth n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)))) (def nqth-seq (nqth 1 0 [0] #{} #{} #{})))")
            .unwrap();
        assert!(eval.eval_source("(doall nqth-seq)").is_err());
        assert!(eval.eval_source("(doall nqth-seq)").is_err());
        // A throwing guard key fails each force the same way.
        eval.eval_source("(do (defn nqky [n r cur c1 c2 c3] (if (= r n) cur (mapcat (fn [c] (if (or (contains? c2 (quot r c)) (contains? c1 c)) [] (nqky n (inc r) (conj cur c) (conj c1 c) (conj c2 (quot r c)) (conj c3 c)))) (range n)))) (def nqky-seq (nqky 4 0 [] #{} #{} #{})))")
            .unwrap();
        assert!(eval.eval_source("(doall nqky-seq)").is_err());
        assert!(eval.eval_source("(doall nqky-seq)").is_err());
        // A non-seqable base fails the splice on each force.
        eval.eval_source("(do (defn nqnu [n r cur c1 c2 c3] (if (= r n) 42 (mapcat (fn [c] (if (or (contains? c1 c)) [] (nqnu n (inc r) (conj cur c) (conj c1 c) (conj c2 c) (conj c3 c)))) (range n)))) (def nqnu-seq (nqnu 1 0 [] #{} #{} #{})))")
            .unwrap();
        assert!(eval.eval_source("(doall nqnu-seq)").is_err());
        assert!(eval.eval_source("(doall nqnu-seq)").is_err());
        let after = super::NQ_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "nq shape never fused");
        let ran_after = super::NQ_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "nq shape never ran natively");
    }

    /// The canonical n-queens guard over the three sets.
    const NQ_GUARD_277: &str =
        "(or (contains? c1 c) (contains? c2 (+ r c)) (contains? c3 (- r c)))";

    /// The canonical n-queens self-call.
    fn nq_rec_277(name: &str) -> String {
        format!("({name} n (inc r) (conj cur c) (conj c1 c) (conj c2 (+ r c)) (conj c3 (- r c)))")
    }

    /// The canonical n-queens step over a guard and an else branch.
    fn nq_step_277(test: &str, els: &str) -> String {
        format!("(mapcat (fn [c] (if {test} [] {els})) (range n))")
    }

    /// A backtracker skeleton (the `r == n` call runs the base, so
    /// near-miss steps decline statically and answer `[[7]]`).
    fn nq_defn_277(name: &str, base: &str, step: &str) -> String {
        format!("(defn {name} [n r cur c1 c2 c3] (if (= r n) {base} {step}))")
    }

    #[test]
    fn nq_backtrack_step_declines_277() {
        // Near-miss heads and step skeletons decline statically.
        let mut eval = crate::boot();
        let step = nq_step_277(NQ_GUARD_277, &nq_rec_277("qstep"));
        let defn = |name: &str, step: &str| nq_defn_277(name, "[cur]", step);
        for (defn_src, call) in [
            // Head: a local test, a non-`=` test, a wrong pair.
            (
                "(defn qh1 [a b c d e f] (if a b c))".to_string(),
                "(= (qh1 1 2 3 4 5 6) 2)".to_string(),
            ),
            (
                "(defn qh2 [a b c d e f] (if (odd? a) b c))".to_string(),
                "(= (qh2 1 2 3 4 5 6) 2)".to_string(),
            ),
            (
                "(defn qh3 [a b c d e f] (if (= a c) b d))".to_string(),
                "(= (qh3 1 2 3 4 5 6) 4)".to_string(),
            ),
            // A base reading past `cur`.
            (
                nq_defn_277("qb1", "[n]", &nq_step_277(NQ_GUARD_277, &nq_rec_277("qb1"))),
                "(= (qb1 0 0 [7] #{} #{} #{}) [0])".to_string(),
            ),
            // Step heads: calls, ranges, and fns.
            (
                defn("qs1", "(map (fn [c] (if (contains? c1 c) [] c)) (range n))"),
                "(= (qs1 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs2", "(mapcat (fn [c] c))"),
                "(= (qs2 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs3", "(mapcat (fn [c] c) [1 2])"),
                "(= (qs3 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs4", "(mapcat (fn [c] c) (take n [1]))"),
                "(= (qs4 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs5", "(mapcat (fn [c] c) (range 0 n))"),
                "(= (qs5 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs6", "(mapcat (fn [c] c) (range r))"),
                "(= (qs6 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs7", "(mapcat map (range n))"),
                "(= (qs7 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs8", "(mapcat (fn ([c] c) ([c d] c)) (range n))"),
                "(= (qs8 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs9", "(mapcat (fn [c & r] c) (range n))"),
                "(= (qs9 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs10", "(mapcat (fn [[a b]] a) (range n))"),
                "(= (qs10 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs11", "(mapcat (fn [c] 1 2) (range n))"),
                "(= (qs11 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs12", "(mapcat (fn [c] (do 1 2)) (range n))"),
                "(= (qs12 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                defn("qs15", "(mapcat (fn [c] (do c)) (range n))"),
                "(= (qs15 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            // A non-`if` body, and no prune branch.
            (
                defn("qs13", "(mapcat (fn [c] c) (range n))"),
                "(= (qs13 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            (
                nq_defn_277(
                    "qs14",
                    "[cur]",
                    &format!(
                        "(mapcat (fn [c] (if {g} 42 {r})) (range n))",
                        g = NQ_GUARD_277,
                        r = nq_rec_277("qs14"),
                    ),
                ),
                "(= (qs14 0 0 [7] #{} #{} #{}) [[7]])".to_string(),
            ),
            // The canonical step declines nowhere (sanity: it fuses
            // and counts).
            (
                nq_defn_277("qstep", "[cur]", &step),
                "(= (count (qstep 4 0 [] #{} #{} #{})) 2)".to_string(),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(&call).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call}"
            );
        }
    }

    #[test]
    fn nq_guards_recur_conjs_decline_277() {
        // Near-miss guards, self-calls, and set conjs decline.
        let mut eval = crate::boot();
        let defn =
            |name: &str, test: &str, els: &str| nq_defn_277(name, "[cur]", &nq_step_277(test, els));
        let call = |name: &str| format!("(= ({name} 0 0 [7] #{{}} #{{}} #{{}}) [[7]])");
        // A self-call skeleton with substitution points.
        let rec = |name: &str, an: &str, ar: &str, acur: &str, a3: &str, a4: &str, a5: &str| {
            format!("({name} {an} {ar} {acur} {a3} {a4} {a5})")
        };
        let canon = |name: &str| {
            rec(
                name,
                "n",
                "(inc r)",
                "(conj cur c)",
                "(conj c1 c)",
                "(conj c2 (+ r c))",
                "(conj c3 (- r c))",
            )
        };
        for (defn_src, call_src) in [
            // Guards: a local test, a non-`contains?` test, bad args,
            // a non-set coll.
            (defn("qg1", "c", &canon("qg1")), call("qg1")),
            (defn("qg2", "(odd? c)", &canon("qg2")), call("qg2")),
            (defn("qg3", "(contains? c1)", &canon("qg3")), call("qg3")),
            (defn("qg4", "(contains? cur c)", &canon("qg4")), call("qg4")),
            // Self-calls: shapes, heads, arities, and args.
            (defn("qr1", NQ_GUARD_277, "(inc c)"), call("qr1")),
            (defn("qr2", NQ_GUARD_277, "((fn [x] x) 1)"), call("qr2")),
            (
                defn(
                    "qr3",
                    NQ_GUARD_277,
                    "(qr3 n (inc r) (conj cur c) (conj c1 c) (conj c2 c))",
                ),
                call("qr3"),
            ),
            (
                defn(
                    "qr4",
                    NQ_GUARD_277,
                    &rec(
                        "qr4",
                        "0",
                        "(inc r)",
                        "(conj cur c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr4"),
            ),
            (
                defn(
                    "qr5",
                    NQ_GUARD_277,
                    &rec(
                        "qr5",
                        "r",
                        "(inc r)",
                        "(conj cur c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr5"),
            ),
            (
                defn(
                    "qr6",
                    NQ_GUARD_277,
                    &rec(
                        "qr6",
                        "n",
                        "r",
                        "(conj cur c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr6"),
            ),
            (
                defn(
                    "qr7",
                    NQ_GUARD_277,
                    &rec(
                        "qr7",
                        "n",
                        "(dec r)",
                        "(conj cur c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr7"),
            ),
            (
                defn(
                    "qr8",
                    NQ_GUARD_277,
                    &rec(
                        "qr8",
                        "n",
                        "(inc)",
                        "(conj cur c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr8"),
            ),
            (
                defn(
                    "qr9",
                    NQ_GUARD_277,
                    &rec(
                        "qr9",
                        "n",
                        "(inc c)",
                        "(conj cur c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr9"),
            ),
            (
                defn(
                    "qr10",
                    NQ_GUARD_277,
                    &rec(
                        "qr10",
                        "n",
                        "(inc r)",
                        "cur",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr10"),
            ),
            (
                defn(
                    "qr11",
                    NQ_GUARD_277,
                    &rec(
                        "qr11",
                        "n",
                        "(inc r)",
                        "(disj cur c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr11"),
            ),
            (
                defn(
                    "qr12",
                    NQ_GUARD_277,
                    &rec(
                        "qr12",
                        "n",
                        "(inc r)",
                        "(conj cur)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr12"),
            ),
            (
                defn(
                    "qr13",
                    NQ_GUARD_277,
                    &rec(
                        "qr13",
                        "n",
                        "(inc r)",
                        "(conj c1 c)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr13"),
            ),
            (
                defn(
                    "qr14",
                    NQ_GUARD_277,
                    &rec(
                        "qr14",
                        "n",
                        "(inc r)",
                        "(conj cur r)",
                        "(conj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qr14"),
            ),
            // Set conjs: shapes, sets, and unguarded keys.
            (
                defn(
                    "qc1",
                    NQ_GUARD_277,
                    &rec(
                        "qc1",
                        "n",
                        "(inc r)",
                        "(conj cur c)",
                        "c1",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qc1"),
            ),
            (
                defn(
                    "qc2",
                    NQ_GUARD_277,
                    &rec(
                        "qc2",
                        "n",
                        "(inc r)",
                        "(conj cur c)",
                        "(disj c1 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qc2"),
            ),
            (
                defn(
                    "qc3",
                    NQ_GUARD_277,
                    &rec(
                        "qc3",
                        "n",
                        "(inc r)",
                        "(conj cur c)",
                        "(conj c1)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qc3"),
            ),
            (
                defn(
                    "qc4",
                    NQ_GUARD_277,
                    &rec(
                        "qc4",
                        "n",
                        "(inc r)",
                        "(conj cur c)",
                        "(conj c2 c)",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qc4"),
            ),
            (
                defn(
                    "qc5",
                    NQ_GUARD_277,
                    &rec(
                        "qc5",
                        "n",
                        "(inc r)",
                        "(conj cur c)",
                        "(conj c1 (+ c 100))",
                        "(conj c2 (+ r c))",
                        "(conj c3 (- r c))",
                    ),
                ),
                call("qc5"),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(&call_src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call_src}"
            );
        }
    }

    #[test]
    fn nq_base_forms_walk_277() {
        // Exotic bases walk every compound form (the `r == n` call
        // runs the base and pins its value).
        let mut eval = crate::boot();
        let step = |name: &str| nq_step_277(NQ_GUARD_277, &nq_rec_277(name));
        for (defn_src, call) in [
            (
                nq_defn_277("qbif", "(if n [cur] [])", &step("qbif")),
                "(= (qbif 0 0 [7] #{} #{} #{}) [[7]])",
            ),
            (
                nq_defn_277("qbdo", "(do [cur])", &step("qbdo")),
                "(= (qbdo 0 0 [7] #{} #{} #{}) [[7]])",
            ),
            (
                nq_defn_277("qbset", "#{cur}", &step("qbset")),
                "(= (qbset 0 0 [7] #{} #{} #{}) #{[7]})",
            ),
            (
                nq_defn_277("qbmap", "{cur 1}", &step("qbmap")),
                "(= (qbmap 0 0 [7] #{} #{} #{}) {[7] 1})",
            ),
            (
                nq_defn_277("qblit", "[cur 42]", &step("qblit")),
                "(= (qblit 0 0 [7] #{} #{} #{}) [[7] 42])",
            ),
            (
                nq_defn_277("qbinv", "((fn [x] x) cur)", &step("qbinv")),
                "(= (qbinv 0 0 [7] #{} #{} #{}) [7])",
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(call).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call}"
            );
        }
        // A throwing base walks the `throw` form, then throws.
        eval.eval_source(&nq_defn_277("qbth", "(throw (quot 1 0))", &step("qbth")))
            .unwrap();
        assert!(eval.eval_source("(qbth 0 0 [7] #{} #{} #{})").is_err());
    }

    #[test]
    fn nq_exec_regs_decline_277() {
        // A fused search with hostile registers runs ordinary (a
        // non-int `n` throws from `(range n)`; the rest still
        // answer seqs).
        let mut eval = crate::boot();
        let pre = super::NQ_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(&nq_defn_277(
            "qregs",
            "[cur]",
            &nq_step_277(NQ_GUARD_277, &nq_rec_277("qregs")),
        ))
        .unwrap();
        let post = super::NQ_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(post > pre, "the regs shape never fused");
        assert!(eval.eval_source("(qregs \"x\" 0 [] #{} #{} #{})").is_err());
        for src in [
            "(seq? (qregs 4 \"r\" [] #{} #{} #{}))",
            "(seq? (qregs 4 0 '(0) #{} #{} #{}))",
            "(seq? (qregs 4 0 [] [] #{} #{}))",
            "(seq? (qregs 4 0 [] #{} [] #{}))",
            "(seq? (qregs 4 0 [] #{} #{} []))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn nq_counts_cover_the_window() {
        // In-window keys count (both halves of the `[-32, 64)`
        // window); out-of-window keys spill to the overflow list
        // and remove back out.
        let mut search = super::QueenGen {
            n: 40,
            guards: smallvec::SmallVec::new(),
            conj: [
                super::QueenKey::Col,
                super::QueenKey::Col,
                super::QueenKey::Col,
            ],
            hit_prunes: true,
            stack: Vec::new(),
            counts: [[0u32; 96]; 3],
            overflow: Vec::new(),
            path: Vec::new(),
            base: std::sync::Arc::new(super::NqBase::Exec {
                exec: Box::new(|_, _| Ok(Value::Nil)),
                nregs: 8,
                cur: 2,
            }),
        };
        assert!(format!("{search:?}").starts_with("QueenGen"));
        for v in [-32, -1, 0, 31, 32, 63] {
            super::queen_insert(&mut search, 1, v);
            assert!(super::queen_present(&search, 1, v));
            assert!(!super::queen_present(&search, 2, v));
            super::queen_remove(&mut search, 1, v);
            assert!(!super::queen_present(&search, 1, v));
        }
        for v in [-33, 64, 1000, i64::MIN, i64::MAX] {
            super::queen_insert(&mut search, 0, v);
            super::queen_insert(&mut search, 0, v);
            assert!(super::queen_present(&search, 0, v));
            super::queen_remove(&mut search, 0, v);
            assert!(super::queen_present(&search, 0, v));
            super::queen_remove(&mut search, 0, v);
            assert!(!super::queen_present(&search, 0, v));
        }
        // Removing an absent overflow key is a no-op.
        super::queen_remove(&mut search, 0, 1000);
        assert!(!super::queen_present(&search, 0, 1000));
    }

    #[test]
    fn pt_build_builds_natively() {
        // The recipe shape builds, bisects, and bounds exactly;
        // exotic nodes fall back per node (forced ordinary via
        // `with-redefs` agrees everywhere).
        let mut eval = crate::boot();
        let before = super::PT_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::PT_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (defn pt-b [pts idx ax] \
               (if (<= (count idx) 1) [idx] \
                 (let [srt (vec (sort-by (fn [i] [(nth (nth pts i) ax) (nth (nth pts i) (- 1 ax)) i]) idx)) \
                       mid (quot (+ (count srt) 1) 2)] \
                   [(subvec srt 0 mid) (subvec srt mid)]))) \
             (defn pt-t [pts idx] \
               (let [xs (map (fn [%] (nth (nth pts %) 0)) idx) \
                     ys (map (fn [%] (nth (nth pts %) 1)) idx) \
                     xmin (apply min xs) xmax (apply max xs) \
                     ymin (apply min ys) ymax (apply max ys) \
                     w (- xmax xmin) h (- ymax ymin)] \
                 [xmin ymin (+ xmax h 1) ymin xmin (+ ymax w 1)])) \
             (defn pt-u [pts idx] \
               (if (= (count idx) 1) \
                 {:leaf true :pt (nth pts (first idx)) :count 1} \
                 (let [classes (vec (mapcat (fn [c] (pt-b pts c 1)) (pt-b pts idx 0))) \
                       kids (mapv (fn [c] (let [u (pt-u pts c)] [(when-not (:leaf u) (pt-t pts c)) u])) classes)] \
                   {:leaf false :kids kids :count (count idx)}))) \
             (def pt-pts [[0 0] [10 0] [0 10] [10 10] [5 5] [3 7]]) \
             (def pt-sb sort-by))",
        )
        .unwrap();
        for src in [
            "(= (pt-u pt-pts [0 1 2 3]) {:leaf false :kids [[nil {:leaf true :pt [0 0] :count 1}] [nil {:leaf true :pt [0 10] :count 1}] [nil {:leaf true :pt [10 0] :count 1}] [nil {:leaf true :pt [10 10] :count 1}]] :count 4})",
            "(= (pt-u pt-pts [0 1 2 3 4 5]) (with-redefs [sort-by (fn [f c] (pt-sb f c))] (pt-u pt-pts [0 1 2 3 4 5])))",
            "(= (pt-u pt-pts [2]) {:leaf true :pt [0 10] :count 1})",
            "(= (pt-u pt-pts (quote (0 1))) (with-redefs [sort-by (fn [f c] (pt-sb f c))] (pt-u pt-pts (quote (0 1)))))",
            "(= (try (pt-u [[0 0] [\"a\" 1]] [0 1]) (catch Exception e (ex-message e))) (try (with-redefs [sort-by (fn [f c] (pt-sb f c))] (pt-u [[0 0] [\"a\" 1]] [0 1])) (catch Exception e (ex-message e))))",
            "(= (do (defn pt-b2 [p i a] :other) \
                 (defn pt-u2 [pts idx] \
                   (if (= (count idx) 1) \
                     {:leaf true :pt (nth pts (first idx)) :count 1} \
                     (let [classes (vec (mapcat (fn [c] (pt-b2 pts c 1)) (pt-b2 pts idx 0))) \
                           kids (mapv (fn [c] (let [u (pt-u2 pts c)] [(when-not (:leaf u) (pt-t pts c)) u])) classes)] \
                       {:leaf false :kids kids :count (count idx)}))) \
                 (try (pt-u2 pt-pts [0 1]) (catch Exception e :thrown))) :thrown)",
            "(= (do (defn pt-u3 [pts idx extra] \
                   (if (= (count idx) 1) \
                     {:leaf true :pt (nth pts (first idx)) :count 1} \
                     {:leaf false :kids [] :count 0})) \
                 (pt-u3 pt-pts [0] 0)) {:leaf true :pt [0 0] :count 1})",
            "(= (do (defn- pt-b7 [pts idx ax] \
                   (if (<= (count idx) 1) [idx] \
                     (let [srt (vec (sort-by (fn [i] [(nth (nth pts i) ax) (nth (nth pts i) (- 1 ax)) i]) idx)) \
                           mid (quot (+ (count srt) 1) 2)] \
                       [(subvec srt 0 mid) (subvec srt mid)]))) \
                 (defn- pt-t7 [pts idx] \
                   (let [xs (map #(nth (nth pts %) 0) idx) \
                         ys (map #(nth (nth pts %) 1) idx) \
                         xmin (apply min xs) xmax (apply max xs) \
                         ymin (apply min ys) ymax (apply max ys) \
                         w (- xmax xmin) h (- ymax ymin)] \
                     [xmin ymin (+ xmax h 1) ymin xmin (+ ymax w 1)])) \
                 (defn- pt-u7 [pts idx] \
                   (if (= (count idx) 1) \
                     {:leaf true :pt (nth pts (first idx)) :count 1} \
                     (let [classes (vec (mapcat #(pt-b7 pts % 1) (pt-b7 pts idx 0))) \
                           kids (mapv (fn [c] (let [u (pt-u7 pts c)] [(when-not (:leaf u) (pt-t7 pts c)) u])) classes)] \
                       {:leaf false :kids kids :count (count idx)}))) \
                 (pt-u7 pt-pts [0 1])) (pt-u pt-pts [0 1]))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Exotic shapes throw exactly where ordinary throws (the
        // fallback runs the ordinary body).
        for src in [
            "(pt-u 42 [0])",
            "(pt-u pt-pts [0 99])",
            "(pt-u pt-pts [0 \"x\"])",
            "(pt-u [[4611686018427387903 -4611686018427387903] [0 1] [1 2] [2 3] [3 4] [4 5]] [0 1 2 3 4 5])",
            "(pt-u pt-pts [])",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
        // A redefined self var runs the stale body ordinarily.
        assert_eq!(
            eval.eval_source("(do (def pt-u-orig pt-u) (defn pt-u [p i] :new) (= (pt-u-orig pt-pts [0]) {:leaf true :pt [0 0] :count 1}))")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        let after = super::PT_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "pt shape never fused");
        let ran_after = super::PT_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "pt shape never ran natively");
    }

    #[test]
    fn bw_accumulate_runs_natively() {
        // The recipe shape accumulates exactly (hand-computed
        // small case plus oracle agrees); exotic inputs fall back
        // per call (forced ordinary via `with-redefs` agrees).
        let mut eval = crate::boot();
        let before = super::BWACC_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::BWACC_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (defn bwac [ac s obs gam xi] \
               (let [t (count obs) \
                     ac (update ac :pi (fn [v] (mapv + v (nth gam 0)))) \
                     ac (reduce (fn [ac tt] \
                                  (reduce (fn [ac2 i] \
                                            (let [m (update-in ac2 [:ad i] + (nth (nth gam tt) i))] \
                                              (reduce (fn [mm j] \
                                                        (update-in mm [:an i j] + (nth (nth (nth xi tt) i) j))) \
                                                      m (range s)))) \
                                          ac (range s))) \
                                ac (range (dec t)))] \
                 (reduce (fn [ac tt] \
                           (reduce (fn [ac2 j] \
                                     (-> ac2 \
                                         (update-in [:bd j] + (nth (nth gam tt) j)) \
                                         (update-in [:bn j (nth obs tt)] + (nth (nth gam tt) j)))) \
                                   ac (range s))) \
                         ac (range t)))) \
             (def bwac0 {:pi [0.0 0.0] :ad [0.0 0.0] :an [[0.0 0.0] [0.0 0.0]] \
                         :bd [0.0 0.0] :bn [[0.0 0.0 0.0] [0.0 0.0 0.0]]}) \
             (def bwop +))",
        )
        .unwrap();
        for src in [
            "(= (bwac bwac0 2 [0 1] [[0.5 0.5] [0.25 0.75]] [[[0.1 0.2] [0.3 0.4]]]) {:pi [0.5 0.5] :ad [0.5 0.5] :an [[0.1 0.2] [0.3 0.4]] :bd [0.75 1.25] :bn [[0.5 0.25 0.0] [0.5 0.75 0.0]]})",
            "(= (bwac bwac0 2 [0 1] [[0.5 0.5] [0.25 0.75]] [[[0.1 0.2] [0.3 0.4]]]) (with-redefs [+ (fn [a b] (bwop a b))] (bwac bwac0 2 [0 1] [[0.5 0.5] [0.25 0.75]] [[[0.1 0.2] [0.3 0.4]]])))",
            "(= (bwac {:pi [1.0] :ad [2.0] :an [[3.0]] :bd [4.0] :bn [[5.0 6.0]] :extra :kept} 1 [1 0] [[0.5] [1.5]] [[[2.5]]]) {:pi [1.5] :ad [2.5] :an [[5.5]] :bd [6.0] :bn [[6.5 6.5]] :extra :kept})",
            "(= (do (defn bwac4 [ac s obs gam] \
                   (let [t (count obs)] \
                     (reduce (fn [ac tt] ac) ac (range t)))) \
                 (bwac4 bwac0 2 [0 1] [[0.5 0.5]])) bwac0)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Exotic inputs run the ordinary body (same values or same
        // errors as forced ordinary).
        for src in [
            "(= (try (bwac [1 2] 2 [0 1] [[0.5 0.5]] [[[0.1]]]) (catch Exception e :thrown)) (try (with-redefs [+ (fn [a b] (bwop a b))] (bwac [1 2] 2 [0 1] [[0.5 0.5]] [[[0.1]]])) (catch Exception e :thrown)))",
            "(= (try (bwac bwac0 2 [0 5] [[0.5 0.5] [0.25 0.75]] [[[0.1 0.2] [0.3 0.4]]]) (catch Exception e :thrown)) (try (with-redefs [+ (fn [a b] (bwop a b))] (bwac bwac0 2 [0 5] [[0.5 0.5] [0.25 0.75]] [[[0.1 0.2] [0.3 0.4]]])) (catch Exception e :thrown)))",
            "(= (try (bwac (dissoc bwac0 :ad) 2 [0 1] [[0.5 0.5] [0.25 0.75]] [[[0.1 0.2] [0.3 0.4]]]) (catch Exception e :thrown)) (try (with-redefs [+ (fn [a b] (bwop a b))] (bwac (dissoc bwac0 :ad) 2 [0 1] [[0.5 0.5] [0.25 0.75]] [[[0.1 0.2] [0.3 0.4]]])) (catch Exception e :thrown)))",
            "(= (try (bwac bwac0 2 [] [] []) (catch Exception e :thrown)) (try (with-redefs [+ (fn [a b] (bwop a b))] (bwac bwac0 2 [] [] [])) (catch Exception e :thrown)))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::BWACC_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "bwacc shape never fused");
        let ran_after = super::BWACC_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "bwacc shape never ran natively");
    }

    #[test]
    fn bw_xis_runs_natively() {
        // The recipe shape totals and normalizes exactly;
        // exotic inputs fall back per call (forced ordinary via
        // `with-redefs` agrees everywhere).
        let mut eval = crate::boot();
        let before = super::BWXIS_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::BWXIS_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (defn bwxp [al be a b obs tt i j] \
               (* (* (* (nth (nth al tt) i) (nth (nth a i) j)) \
                     (nth (nth b j) (nth obs (inc tt)))) \
                  (nth (nth be (inc tt)) j))) \
             (defn bwxs [al be a b obs] \
               (let [s (count a) \
                     t (count obs)] \
                 (mapv (fn [tt] \
                         (let [tot (reduce + (for [i (range s) j (range s)] \
                                                      (bwxp al be a b obs tt i j)))] \
                           (mapv (fn [i] \
                                   (mapv (fn [j] \
                                           (/ (bwxp al be a b obs tt i j) tot)) \
                                         (range s))) \
                                 (range s)))) \
                       (range (dec t))))) \
             (def bwop +))",
        )
        .unwrap();
        for src in [
            "(= (bwxs [[0.5 0.5] [0.5 0.5]] [[1.0 1.0] [1.0 1.0]] [[0.5 0.5] [0.5 0.5]] [[0.5 0.5] [0.5 0.5]] [0 1]) [[[0.25 0.25] [0.25 0.25]]])",
            "(= (bwxs [[0.5 0.25] [1.0 2.0]] [[1.0 1.5] [2.0 2.5]] [[0.5 1.5] [2.5 3.5]] [[1.5 2.5 3.5] [4.5 5.5 6.5]] [2 0]) (with-redefs [+ (fn [a b] (bwop a b))] (bwxs [[0.5 0.25] [1.0 2.0]] [[1.0 1.5] [2.0 2.5]] [[0.5 1.5] [2.5 3.5]] [[1.5 2.5 3.5] [4.5 5.5 6.5]] [2 0])))",
            "(= (bwxs [] [] [] [] []) [])",
            "(= (do (defn bwxs4 [al be a b] \
                   (let [s (count a)] \
                     (mapv (fn [tt] tt) (range s)))) \
                 (bwxs4 [] [] [[1]] [])) [0])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Exotic inputs run the ordinary body (same values or same
        // errors as forced ordinary).
        for src in [
            "(= (try (bwxs [[\"a\"]] [[1.0]] [[1.0]] [[1.0]] [0 1]) (catch Exception e :thrown)) (try (with-redefs [+ (fn [a b] (bwop a b))] (bwxs [[\"a\"]] [[1.0]] [[1.0]] [[1.0]] [0 1])) (catch Exception e :thrown)))",
            "(= (try (bwxs [[0.5]] [[1.0]] [[0.5]] [[0.5]] [0 9]) (catch Exception e :thrown)) (try (with-redefs [+ (fn [a b] (bwop a b))] (bwxs [[0.5]] [[1.0]] [[0.5]] [[0.5]] [0 9])) (catch Exception e :thrown)))",
            "(= (do (defn bwxp2 [al be a b obs tt i j] :other) \
                 (defn bwxs2 [al be a b obs] \
                   (let [s (count a) \
                         t (count obs)] \
                     (mapv (fn [tt] \
                             (let [tot (reduce + (for [i (range s) j (range s)] \
                                                          (bwxp2 al be a b obs tt i j)))] \
                               (mapv (fn [i] \
                                       (mapv (fn [j] \
                                               (/ (bwxp2 al be a b obs tt i j) tot)) \
                                             (range s))) \
                                     (range s)))) \
                           (range (dec t))))) \
                 (try (bwxs2 [[0.5]] [[1.0]] [[0.5]] [[0.5]] [0 1]) (catch Exception e :thrown))) :thrown)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::BWXIS_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "bwxis shape never fused");
        let ran_after = super::BWXIS_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "bwxis shape never ran natively");
    }

    #[test]
    fn redgw_folds_natively() {
        // The recipe shape folds exactly; forced ordinary (a `+`
        // wrapper breaks every bypassed site) agrees everywhere.
        let mut eval = crate::boot();
        let before = super::REDGW_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::REDGW_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (def SCALE 1000)                (def MOD 2147483648)                (defn red-advance [{:keys [wqn wqd] :as st} t]                  (loop [q (:q st) avg (:avg st) now (:now st)]                    (if (> now t)                      (assoc st :q q :avg avg :now now)                      (if (pos? q)                        (recur (dec q) avg (inc now))                        (recur q (quot (* avg (- wqd wqn)) wqd) (inc now))))))                (defn red-arrive [{:keys [wqn wqd mn mx pn pd cap q avg count rng] :as st}]                  (let [avg (quot (+ (* avg (- wqd wqn)) (* wqn q SCALE)) wqd)]                    (cond                      (= q cap) [(assoc st :avg avg :count 0) \"DROP\"]                      (< avg (* mn SCALE)) [(assoc st :avg avg :q (inc q) :count 0) \"ENQUEUE\"]                      (>= avg (* mx SCALE)) [(assoc st :avg avg :count 0) \"DROP\"]                      :else (let [count (inc count)                                  a (- avg (* mn SCALE))                                  r (* (- mx mn) SCALE)]                              (if (>= (* count pn a) (* pd r))                                [(assoc st :avg avg :count 0) \"DROP\"]                                (let [rng (mod (+ (* 1103515245 rng) 12345) MOD)]                                  (if (< (* rng (- (* pd r) (* count pn a))) (* MOD pn a))                                    [(assoc st :avg avg :count 0 :rng rng) \"DROP\"]                                    [(assoc st :avg avg :q (inc q) :count count :rng rng) \"ENQUEUE\"])))))))                (def redst {:wqn 1 :wqd 64 :mn 10 :mx 40 :pn 1 :pd 20 :cap 100                            :q 0 :avg 0 :count 0 :rng 4242 :now 0})                (defn redrun [st arrivals]                  (reduce (fn [[st o] t]                            (let [[st2 line] (red-arrive (red-advance st t))]                              [st2 (conj o line)]))                          [st []] arrivals))                (def redop +))",
        )
        .unwrap();
        for src in [
            "(= (redrun redst [0 1 1 1 2 5 8]) (with-redefs [+ (fn [a b] (redop a b))] (redrun redst [0 1 1 1 2 5 8])))",
            "(= (redrun redst []) [redst []])",
            "(= (redrun (assoc redst :cap 0) [0 0 0]) (with-redefs [+ (fn [a b] (redop a b))] (redrun (assoc redst :cap 0) [0 0 0])))",
            "(= (redrun (assoc redst :q 30 :avg 90000 :mx 1000 :cap 1000) [0 1 2 3]) (with-redefs [+ (fn [a b] (redop a b))] (redrun (assoc redst :q 30 :avg 90000 :mx 1000 :cap 1000) [0 1 2 3])))",
            "(= (redrun (assoc redst :zzz 9) [0 1]) (with-redefs [+ (fn [a b] (redop a b))] (redrun (assoc redst :zzz 9) [0 1])))",
            "(= (:zzz (first (redrun (assoc redst :zzz 9) [0 1]))) 9)",
            "(= (redrun redst (take 4 (drop 1 [0 1 1 1 2 5 8]))) (with-redefs [+ (fn [a b] (redop a b))] (redrun redst (take 4 (drop 1 [0 1 1 1 2 5 8])))))",
            "(= (with-redefs [MOD -100] (redrun redst [0 1 2])) (with-redefs [MOD -100 + (fn [a b] (redop a b))] (redrun redst [0 1 2])))",
            "(= (with-redefs [MOD 0] (try (redrun (assoc redst :q 3 :avg 50000 :mx 1000000 :cap 1000) [0]) (catch ArithmeticException e :divz))) (with-redefs [MOD 0 + (fn [a b] (redop a b))] (try (redrun (assoc redst :q 3 :avg 50000 :mx 1000000 :cap 1000) [0]) (catch ArithmeticException e :divz))))",
            "(= (try (redrun (assoc redst :wqd 0) [0]) (catch ArithmeticException e :div0)) (with-redefs [+ (fn [a b] (redop a b))] (try (redrun (assoc redst :wqd 0) [0]) (catch ArithmeticException e :div0))))",
            "(= (try (redrun (assoc redst :wqn 9223372036854775807 :q 5) [0]) (catch ArithmeticException e :over)) (with-redefs [+ (fn [a b] (redop a b))] (try (redrun (assoc redst :wqn 9223372036854775807 :q 5) [0]) (catch ArithmeticException e :over))))",
            "(= (try (redrun redst [0 \"x\" 1]) (catch Exception e :thrown)) (with-redefs [+ (fn [a b] (redop a b))] (try (redrun redst [0 \"x\" 1]) (catch Exception e :thrown))))",
            "(= (do (def redlog (atom [])) [(try (redrun redst (map (fn [t] (do (swap! redlog conj t) t)) [0 1 \"x\" 2])) (catch Exception e :thrown)) @redlog]) (with-redefs [+ (fn [a b] (redop a b))] (do (reset! redlog []) [(try (redrun redst (map (fn [t] (do (swap! redlog conj t) t)) [0 1 \"x\" 2])) (catch Exception e :thrown)) @redlog])))",
            "(= (let [[fin out] (redrun (with-meta redst {:a 1}) [0 1])] [(meta fin) out]) [{:a 1} (second (with-redefs [+ (fn [a b] (redop a b))] (redrun (with-meta redst {:a 1}) [0 1])))])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::REDGW_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "redgw shape never fused");
        let ran_after = super::REDGW_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "redgw shape never ran natively");
        // Redefined callees, scales, eductions, and sorted maps
        // stay ordinary (agreeing with forced ordinary proves the
        // fallback: native would answer otherwise).
        for src in [
            "(= (with-redefs [red-advance (fn [st t] st)] (redrun redst [0 1])) (with-redefs [red-advance (fn [st t] st) + (fn [a b] (redop a b))] (redrun redst [0 1])))",
            "(= (with-redefs [red-arrive (fn [st] [st \"D\"])] (redrun redst [0 1])) (with-redefs [red-arrive (fn [st] [st \"D\"]) + (fn [a b] (redop a b))] (redrun redst [0 1])))",
            "(= (try (with-redefs [SCALE \"x\"] (redrun redst [0])) (catch Exception e :thrown)) :thrown)",
            "(= (redrun redst (eduction (map inc) [0 1])) (with-redefs [+ (fn [a b] (redop a b))] (redrun redst (eduction (map inc) [0 1]))))",
            "(= (redrun (into (sorted-map) redst) [0 1]) (with-redefs [+ (fn [a b] (redop a b))] (redrun (into (sorted-map) redst) [0 1])))",
            "(= (try (redrun {:q 0} [0 1]) (catch Exception e :thrown)) (with-redefs [+ (fn [a b] (redop a b))] (try (redrun {:q 0} [0 1]) (catch Exception e :thrown))))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn redgw_folds_recipe_shape() {
        // The recipe's exact structure (`defn-`, `^:const`,
        // computed `MOD`, top-level lets, lazy take/drop
        // arrivals): the frame floats, and native still agrees
        // with forced ordinary.
        let mut eval = crate::boot();
        let ran_before = super::REDGW_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (def ^:const SCALE 1000) \
               (def ^:const MOD (bit-shift-left 1 31)) \
               (defn- red-advance [{:keys [wqn wqd] :as st} t] \
                 (loop [q (:q st) avg (:avg st) now (:now st)] \
                   (if (> now t) \
                     (assoc st :q q :avg avg :now now) \
                     (if (pos? q) \
                       (recur (dec q) avg (inc now)) \
                       (recur q (quot (* avg (- wqd wqn)) wqd) (inc now)))))) \
               (defn- red-arrive [{:keys [wqn wqd mn mx pn pd cap q avg count rng] :as st}] \
                 (let [avg (quot (+ (* avg (- wqd wqn)) (* wqn q SCALE)) wqd)] \
                   (cond                      (= q cap) [(assoc st :avg avg :count 0) \"DROP\"]                      (< avg (* mn SCALE)) [(assoc st :avg avg :q (inc q) :count 0) \"ENQUEUE\"]                      (>= avg (* mx SCALE)) [(assoc st :avg avg :count 0) \"DROP\"]                      :else (let [count (inc count)                                  a (- avg (* mn SCALE))                                  r (* (- mx mn) SCALE)]                              (if (>= (* count pn a) (* pd r))                                [(assoc st :avg avg :count 0) \"DROP\"]                                (let [rng (mod (+ (* 1103515245 rng) 12345) MOD)]                                  (if (< (* rng (- (* pd r) (* count pn a))) (* MOD pn a))                                    [(assoc st :avg avg :count 0 :rng rng) \"DROP\"]                                    [(assoc st :avg avg :q (inc q) :count count :rng rng) \"ENQUEUE\"]))))))) \
               (def nums [1 64 10 40 1 20 100 4242 7 0 1 1 1 2 5 8]) (def redop +))",
        )
        .unwrap();
        for src in [
            "(= (let [[wqn wqd mn mx pn pd cap seed] (take 8 nums) m (nth nums 8) arrivals (take m (drop 9 nums)) st {:wqn wqn :wqd wqd :mn mn :mx mx :pn pn :pd pd :cap cap :q 0 :avg 0 :count 0 :rng seed :now 0} [fin out] (reduce (fn [[st o] t] (let [[st2 line] (red-arrive (red-advance st t))] [st2 (conj o line)])) [st []] arrivals)] [fin out]) (with-redefs [+ (fn [a b] (redop a b))] (let [[wqn wqd mn mx pn pd cap seed] (take 8 nums) m (nth nums 8) arrivals (take m (drop 9 nums)) st {:wqn wqn :wqd wqd :mn mn :mx mx :pn pn :pd pd :cap cap :q 0 :avg 0 :count 0 :rng seed :now 0} [fin out] (reduce (fn [[st o] t] (let [[st2 line] (red-arrive (red-advance st t))] [st2 (conj o line)])) [st []] arrivals)] [fin out])))",
            "(= (let [st {:wqn 2 :wqd 16 :mn 5 :mx 50 :pn 3 :pd 7 :cap 4 :q 1 :avg 100 :count 0 :rng 7 :now 0} [fin out] (reduce (fn [[st o] t] (let [[st2 line] (red-arrive (red-advance st t))] [st2 (conj o line)])) [st []] (range 0 20 3))] [fin out]) (with-redefs [+ (fn [a b] (redop a b))] (let [st {:wqn 2 :wqd 16 :mn 5 :mx 50 :pn 3 :pd 7 :cap 4 :q 1 :avg 100 :count 0 :rng 7 :now 0} [fin out] (reduce (fn [[st o] t] (let [[st2 line] (red-arrive (red-advance st t))] [st2 (conj o line)])) [st []] (range 0 20 3))] [fin out])))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let ran_after = super::REDGW_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "recipe shape never ran natively");
    }

    /// A RED program under the program's own names (`clock` reads
    /// and writes the clock field, `q_put` writes the queue on exit,
    /// `shed3` is the third guard's verdict line).
    fn red_named_277(clock: &str, q_put: &str, shed3: &str) -> String {
        format!(
            "(do (def SC2 100) (def M2 (bit-shift-left 1 24)) (def redop2 +) \
               (defn adv2 [{{:keys [num den] :as s}} t] \
                 (loop [q (:queue s) avg (:mean s) now ({clock} s)] \
                   (if (> now t) \
                     (assoc s {q_put} q :mean avg {clock} now) \
                     (if (pos? q) \
                       (recur (dec q) avg (inc now)) \
                       (recur q (quot (* avg (- den num)) den) (inc now)))))) \
               (defn arr2 [{{:keys [num den lo hi pnum pden limit queue mean hits seed] :as s}}] \
                 (let [mean (quot (+ (* mean (- den num)) (* num queue SC2)) den)] \
                   (cond (= queue limit) [(assoc s :mean mean :hits 0) \"shed\"] \
                         (< mean (* lo SC2)) [(assoc s :mean mean :queue (inc queue) :hits 0) \"keep\"] \
                         (>= mean (* hi SC2)) [(assoc s :mean mean :hits 0) {shed3}] \
                         :otherwise (let [hits (inc hits) a (- mean (* lo SC2)) r (* (- hi lo) SC2)] \
                           (if (>= (* hits pnum a) (* pden r)) \
                             [(assoc s :mean mean :hits 0) \"shed\"] \
                             (let [seed (mod (+ (* 69069 seed) 1) M2)] \
                               (if (< (* seed (- (* pden r) (* hits pnum a))) (* M2 pnum a)) \
                                 [(assoc s :mean mean :hits 0 :seed seed) \"shed\"] \
                                 [(assoc s :mean mean :queue (inc queue) :hits hits :seed seed) \"keep\"]))))))) \
               (defn run2 [st xs] (reduce (fn [[st o] t] (let [[st2 line] (arr2 (adv2 st t))] [st2 (conj o line)])) [st []] xs)))"
        )
    }

    #[test]
    fn redgw_takes_names_from_the_program() {
        // Any field keywords, verdict lines, LCG literals and `cond`
        // default fuse (captured from the source, then reused); a
        // field two roles share, or a role spelled two ways, is a
        // different program and stays ordinary. Every variant agrees
        // with forced ordinary (a rebound `+` breaks a bypassed site).
        let mut eval = crate::boot();
        let st = "{:num 2 :den 16 :lo 5 :hi 50 :pnum 3 :pden 7 :limit 4 :queue 1 :mean 100 :hits 0 :seed 7 :clock 0}";
        let check = format!(
            "(= (run2 {st} (range 0 60 3)) (with-redefs [+ (fn [a b] (redop2 a b))] (run2 {st} (range 0 60 3))))"
        );
        for (clock, q_put, shed3, native) in [
            (":clock", ":queue", "\"shed\"", true),
            (":hits", ":queue", "\"shed\"", false),
            (":clock", ":q", "\"shed\"", false),
            (":clock", ":queue", "\"Shed\"", false),
        ] {
            eval.eval_source(&red_named_277(clock, q_put, shed3))
                .unwrap();
            let ran_before = super::REDGW_RAN.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(
                eval.eval_source(&check).unwrap().last(),
                Some(&Value::Bool(true)),
                "{clock} {q_put} {shed3}"
            );
            let ran_after = super::REDGW_RAN.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(ran_after > ran_before, native, "{clock} {q_put} {shed3}");
        }
        // The lines are the program's own strings.
        let lines = format!("(every? #{{\"shed\" \"keep\"}} (second (run2 {st} (range 0 60 3))))");
        assert_eq!(
            eval.eval_source(&lines).unwrap().last(),
            Some(&Value::Bool(true))
        );
    }

    #[test]
    fn bfs_loop_fuses_distances_277() {
        // The adjacency-BFS fuses and answers distances.
        let mut eval = crate::boot();
        let before = super::BFS_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(defn bfs277 [adj q0 d0] (loop [q q0 d d0] (if (empty? q) d (let [u (peek q) [q2 d2] (reduce (fn [[rq rd] w] (if (neg? (nth rd w)) [(conj rq w) (assoc rd w (inc (nth rd u)))] [rq rd])) [(pop q) d] (nth adj u))] (recur q2 d2)))))",
        )
        .unwrap();
        for src in [
            "(= (bfs277 [[1] [0 2] [1]] (conj clojure.lang.PersistentQueue/EMPTY 0) [0 -1 -1]) [0 1 2])",
            "(= (bfs277 [[1] [0 2] [1]] clojure.lang.PersistentQueue/EMPTY [7 7 7]) [7 7 7])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::BFS_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "bfs shape never fused");
    }

    /// The canonical BFS neighbor step.
    const BFS_RFN_277: &str = "(fn [[rq rd] w] (if (neg? (nth rd w)) [(conj rq w) (assoc rd w (inc (nth rd u)))] [rq rd]))";

    /// A BFS reduce over a step fn, inits, and neighbor coll.
    fn bfs_red_277(rfn: &str, init: &str, coll: &str) -> String {
        format!("(reduce {rfn} {init} {coll})")
    }

    /// The canonical BFS reduce.
    fn bfs_red_canon_277() -> String {
        bfs_red_277(BFS_RFN_277, "[(pop q) d]", "(nth adj u)")
    }

    /// A BFS loop body over a custom else branch.
    fn bfs_loop_277(els: &str) -> String {
        format!("(loop [q q0 d d0] (if (empty? q) d {els}))")
    }

    /// A BFS step `let` (an empty queue answers the seeds, so
    /// near-misses decline statically without running the step).
    fn bfs_let_277(u_init: &str, pat: &str, red: &str, lbody: &str) -> String {
        format!("(let [u {u_init} [{pat}] {red}] {lbody})")
    }

    /// A BFS backtracker skeleton.
    fn bfs_defn_277(name: &str, loop_src: &str) -> String {
        format!("(defn {name} [adj q0 d0] {loop_src})")
    }

    #[test]
    fn bfs_head_adj_declines_277() {
        // Near-miss heads and adjacency reduces decline statically.
        let mut eval = crate::boot();
        let red = bfs_red_canon_277();
        let defn = |name: &str, els: &str| bfs_defn_277(name, &bfs_loop_277(els));
        let call = |name: &str| {
            format!(
                "(= ({name} [[1] [0 2] [1]] clojure.lang.PersistentQueue/EMPTY [0 -1 -1]) [0 -1 -1])"
            )
        };
        for (defn_src, call_src) in [
            // Head: bindings, bodies, and branches.
            (
                "(defn bh1 [a b] (loop [q a] (if (empty? q) 1 2)))".to_string(),
                "(= (bh1 clojure.lang.PersistentQueue/EMPTY 0) 1)".to_string(),
            ),
            (
                "(defn bh2 [a b c] (loop [[x y] a d b] (if (empty? d) 1 2)))".to_string(),
                "(= (bh2 [1 2] clojure.lang.PersistentQueue/EMPTY 0) 1)".to_string(),
            ),
            (
                "(defn bh3 [a b] (loop [q a d b] 1 2))".to_string(),
                "(= (bh3 0 0) 2)".to_string(),
            ),
            (
                "(defn bh4 [a b] (loop [q a d b] 42))".to_string(),
                "(= (bh4 0 0) 42)".to_string(),
            ),
            (
                bfs_defn_277("bh5", "(loop [q q0 d d0] (if (empty? q) q (let [u 1] u)))"),
                "(empty? (bh5 0 clojure.lang.PersistentQueue/EMPTY 0))".to_string(),
            ),
            (
                bfs_defn_277("bh6", "(loop [q q0 d d0] (if (empty? q) d 42))"),
                "(= (bh6 0 clojure.lang.PersistentQueue/EMPTY [0 -1 -1]) [0 -1 -1])".to_string(),
            ),
            // Step lets: shapes, bodies, and recurs.
            (defn("bl1", "(let [u (peek q)] (recur q d))"), call("bl1")),
            (
                defn(
                    "bl2",
                    &bfs_let_277("(peek q)", "q2 d2 e3", &red, "(recur q2 d2)"),
                ),
                call("bl2"),
            ),
            (
                defn("bl3", &bfs_let_277("(peek q)", "q2 d2", &red, "1 2")),
                call("bl3"),
            ),
            (
                defn("bl4", &bfs_let_277("(peek q)", "q2 d2", &red, "42")),
                call("bl4"),
            ),
            (
                defn(
                    "bl5",
                    &bfs_let_277("(peek q)", "q2 d2", &red, "(recur (pop q) d2)"),
                ),
                call("bl5"),
            ),
            (
                defn(
                    "bl6",
                    &bfs_let_277("(peek q)", "q2 d2", &red, "(recur q2 q2)"),
                ),
                call("bl6"),
            ),
            (
                defn(
                    "bl7",
                    &bfs_let_277("(peek q)", "q2 d2", &red, "(recur q q2)"),
                ),
                call("bl7"),
            ),
            (
                defn("bl8", &bfs_let_277("q", "q2 d2", &red, "(recur q2 d2)")),
                call("bl8"),
            ),
            (
                defn(
                    "bl9",
                    &bfs_let_277("(peek d)", "q2 d2", &red, "(recur q2 d2)"),
                ),
                call("bl9"),
            ),
            // Adjacency: inits and neighbor colls.
            (
                defn(
                    "ba1",
                    &bfs_let_277("(peek q)", "q2 d2", "42", "(recur q2 d2)"),
                ),
                call("ba1"),
            ),
            (
                defn(
                    "ba2",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "42", "(nth adj u)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba2"),
            ),
            (
                defn(
                    "ba3",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[(pop q)]", "(nth adj u)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba3"),
            ),
            (
                defn(
                    "ba4",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[42 d]", "(nth adj u)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba4"),
            ),
            (
                defn(
                    "ba5",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[(pop d) d]", "(nth adj u)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba5"),
            ),
            (
                defn(
                    "ba6",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[(pop q) q]", "(nth adj u)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba6"),
            ),
            (
                defn(
                    "ba7",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[(pop q) d]", "42"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba7"),
            ),
            (
                defn(
                    "ba8",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[(pop q) d]", "(nth adj q)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba8"),
            ),
            (
                defn(
                    "ba9",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[(pop q) d]", "(nth [1] u)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba9"),
            ),
            // An enclosed adjacency declines the shape.
            (
                defn(
                    "ba10",
                    &bfs_let_277(
                        "(peek q)",
                        "q2 d2",
                        &bfs_red_277(BFS_RFN_277, "[(pop q) d]", "(nth d u)"),
                        "(recur q2 d2)",
                    ),
                ),
                call("ba10"),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(&call_src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call_src}"
            );
        }
    }

    #[test]
    fn bfs_rfn_take_declines_277() {
        // Near-miss step fns and take branches decline statically.
        let mut eval = crate::boot();
        let defn = |name: &str, rfn: &str| {
            bfs_defn_277(
                name,
                &bfs_loop_277(&bfs_let_277(
                    "(peek q)",
                    "q2 d2",
                    &bfs_red_277(rfn, "[(pop q) d]", "(nth adj u)"),
                    "(recur q2 d2)",
                )),
            )
        };
        let call = |name: &str| {
            format!(
                "(= ({name} [[1] [0 2] [1]] clojure.lang.PersistentQueue/EMPTY [0 -1 -1]) [0 -1 -1])"
            )
        };
        // A step fn over params, test, take, and keep branches.
        let rfn = |params: &str, test: &str, then: &str, els: &str| {
            format!("(fn [{params}] (if {test} {then} {els}))")
        };
        let test = "(neg? (nth rd w))";
        let take = "[(conj rq w) (assoc rd w (inc (nth rd u)))]";
        let keep = "[rq rd]";
        for (defn_src, call_src) in [
            // Step fns: shapes and arities.
            (defn("br1", "conj"), call("br1")),
            (defn("br2", "(fn ([[rq rd] w] 1) ([x] 2))"), call("br2")),
            (defn("br3", "(fn [[rq rd] & w] 1)"), call("br3")),
            (defn("br4", "(fn [[rq rd]] 1)"), call("br4")),
            (
                defn(
                    "br5",
                    &rfn("rq w", "(neg? (nth rq w))", "[(conj rq w) rq]", "[rq rq]"),
                ),
                call("br5"),
            ),
            (
                defn(
                    "br6",
                    &rfn(
                        "[rq rd] [x]",
                        "(neg? (nth rd x))",
                        "[(conj rq x) (assoc rd x (inc (nth rd u)))]",
                        "[rq rd]",
                    ),
                ),
                call("br6"),
            ),
            (defn("br7", "(fn [[rq rd] w] 1 2)"), call("br7")),
            (defn("br8", "(fn [[rq rd] w] 42)"), call("br8")),
            (
                defn("br9", &rfn("[rq rd] w", test, take, "42")),
                call("br9"),
            ),
            (
                defn("br10", &rfn("[rq rd] w", test, take, "[rq]")),
                call("br10"),
            ),
            (
                defn("br11", &rfn("[rq rd] w", test, take, "[rd rd]")),
                call("br11"),
            ),
            (
                defn("br12", &rfn("[rq rd] w", test, take, "[rq rq]")),
                call("br12"),
            ),
            // Tests: `neg?` over the distance row.
            (
                defn("bt1", &rfn("[rq rd] w", "(odd? (nth rd w))", take, keep)),
                call("bt1"),
            ),
            (
                defn("bt2", &rfn("[rq rd] w", "(neg? 42)", take, keep)),
                call("bt2"),
            ),
            (
                defn("bt3", &rfn("[rq rd] w", "(neg? (nth rq w))", take, keep)),
                call("bt3"),
            ),
            (
                defn("bt4", &rfn("[rq rd] w", "(neg? (nth rd rq))", take, keep)),
                call("bt4"),
            ),
            // Takes: shapes and queue conjs.
            (
                defn("bk1", &rfn("[rq rd] w", test, "42", keep)),
                call("bk1"),
            ),
            (
                defn("bk2", &rfn("[rq rd] w", test, "[(conj rq w)]", keep)),
                call("bk2"),
            ),
            (
                defn(
                    "bk3",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[42 (assoc rd w (inc (nth rd u)))]",
                        keep,
                    ),
                ),
                call("bk3"),
            ),
            (
                defn(
                    "bk4",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[(conj rd w) (assoc rd w (inc (nth rd u)))]",
                        keep,
                    ),
                ),
                call("bk4"),
            ),
            (
                defn(
                    "bk5",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[(conj rq rq) (assoc rd w (inc (nth rd u)))]",
                        keep,
                    ),
                ),
                call("bk5"),
            ),
            // Takes: distance assocs and increments.
            (
                defn("bs1", &rfn("[rq rd] w", test, "[(conj rq w) 42]", keep)),
                call("bs1"),
            ),
            (
                defn(
                    "bs2",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[(conj rq w) (assoc rq w (inc (nth rd u)))]",
                        keep,
                    ),
                ),
                call("bs2"),
            ),
            (
                defn(
                    "bs3",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[(conj rq w) (assoc rd rd (inc (nth rd u)))]",
                        keep,
                    ),
                ),
                call("bs3"),
            ),
            (
                defn(
                    "bs4",
                    &rfn("[rq rd] w", test, "[(conj rq w) (assoc rd w 42)]", keep),
                ),
                call("bs4"),
            ),
            (
                defn(
                    "bs5",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[(conj rq w) (assoc rd w (inc 42))]",
                        keep,
                    ),
                ),
                call("bs5"),
            ),
            (
                defn(
                    "bs6",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[(conj rq w) (assoc rd w (inc (nth rq u)))]",
                        keep,
                    ),
                ),
                call("bs6"),
            ),
            (
                defn(
                    "bs7",
                    &rfn(
                        "[rq rd] w",
                        test,
                        "[(conj rq w) (assoc rd w (inc (nth rd w)))]",
                        keep,
                    ),
                ),
                call("bs7"),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(&call_src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call_src}"
            );
        }
    }

    #[test]
    fn bfs_kernel_guards_decline_277() {
        // A fused search with hostile buffers runs the ordinary
        // loop (which throws past the same bad value).
        let mut eval = crate::boot();
        eval.eval_source(
            "(defn bfs277k [adj q0 d0] (loop [q q0 d d0] (if (empty? q) d (let [u (peek q) [q2 d2] (reduce (fn [[rq rd] w] (if (neg? (nth rd w)) [(conj rq w) (assoc rd w (inc (nth rd u)))] [rq rd])) [(pop q) d] (nth adj u))] (recur q2 d2))))) (def EK clojure.lang.PersistentQueue/EMPTY)",
        )
        .unwrap();
        // A vector queue runs ordinary and still answers.
        assert_eq!(
            eval.eval_source("(= (bfs277k [[1] [0 2] [1]] [0] [0 -1 -1]) [0 1 2])")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        // Distances keep their metadata.
        assert_eq!(
            eval.eval_source("(= (meta (bfs277k [[1] [0 2] [1]] (conj EK 0) (with-meta [0 -1 -1] {:a 1}))) {:a 1})")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        for src in [
            // Hostile seeds and buffers.
            "(bfs277k [[1] [0 2] [1]] (conj EK 0) 5)",
            "(bfs277k [[1] [0 2] [1]] (conj EK 0 \"x\") [0 -1 -1])",
            "(bfs277k [[1] [0 2] [1]] (conj EK 0 -1) [0 -1 -1])",
            "(bfs277k [[1] [0 2] [1]] (conj EK 0) [0 \"x\" -1])",
            "(bfs277k 5 (conj EK 0) [0 -1 -1])",
            "(bfs277k [[1]] (conj EK 0) [0 -1 -1])",
            "(bfs277k [[1] [0 2] [1]] (conj EK 5) [0 -1 -1])",
            "(bfs277k [[1] 5 [1]] (conj EK 0) [0 -1 -1])",
            // Hostile neighbors.
            "(bfs277k [[\"x\"] [0 2] [1]] (conj EK 0) [0 -1 -1])",
            "(bfs277k [[-1] [0 2] [1]] (conj EK 0) [0 -1 -1])",
            "(bfs277k [[9] [0 2] [1]] (conj EK 0) [0 -1 -1])",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
        // A rebound step fn misses the sites; the ordinary loop
        // answers with distances unvisited.
        assert_eq!(
            eval.eval_source("(= (with-redefs [neg? (fn [_] false)] (bfs277k [[1] [0 2] [1]] (conj EK 0) [0 -1 -1])) [0 -1 -1])")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
    }

    #[test]
    fn ts_level_drains_natively() {
        // The recipe BFS drains exactly; forced ordinary (a
        // `conj` wrapper breaks every bypassed site) agrees
        // everywhere, including exotic items mid-drain.
        let mut eval = crate::boot();
        let before = super::TSLEVEL_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::TSLEVEL_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (defn tsbfs [root]                  (loop [q (conj clojure.lang.PersistentQueue/EMPTY root) acc []]                    (if (empty? q) acc                      (let [u (peek q)]                        (if (nil? u)                          (recur (pop q) (conj acc \"#\"))                          (recur (conj (pop q) (nth u 1) (nth u 2))                                 (conj acc (str (nth u 0)))))))))                (defn tsbfs2 [q0 a0]                  (loop [q q0 acc a0]                    (if (empty? q) acc                      (let [u (peek q)]                        (if (nil? u)                          (recur (pop q) (conj acc \"#\"))                          (recur (conj (pop q) (nth u 1) (nth u 2))                                 (conj acc (str (nth u 0)))))))))                (def tsop conj))",
        )
        .unwrap();
        for src in [
            "(= (tsbfs [1 [2 nil nil] [3 nil nil]]) [\"1\" \"2\" \"3\" \"#\" \"#\" \"#\" \"#\"])",
            "(= (tsbfs nil) [\"#\"])",
            "(= (tsbfs [1 [2 [4 nil nil] nil] [3 nil [5 nil nil]]]) (with-redefs [conj (fn [c & xs] (apply tsop c xs))] (tsbfs [1 [2 [4 nil nil] nil] [3 nil [5 nil nil]]])))",
            "(= (try (tsbfs [[1 2] 3 4]) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [conj (fn [c & xs] (apply tsop c xs))] (try (tsbfs [[1 2] 3 4]) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (tsbfs [\"s\" nil nil]) (with-redefs [conj (fn [c & xs] (apply tsop c xs))] (tsbfs [\"s\" nil nil])))",
            "(= (try (tsbfs [1 2]) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [conj (fn [c & xs] (apply tsop c xs))] (try (tsbfs [1 2]) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (tsbfs2 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil] :kw) []) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [conj (fn [c & xs] (apply tsop c xs))] (try (tsbfs2 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil] :kw) []) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (let [r (tsbfs2 clojure.lang.PersistentQueue/EMPTY (with-meta [] {:a 1}))] [(meta r) r]) [{:a 1} []])",
            "(= (meta (tsbfs2 (with-meta (conj clojure.lang.PersistentQueue/EMPTY nil) {:q 1}) [])) nil)",
            "(= (meta (tsbfs2 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil]) (with-meta [] {:a 1}))) {:a 1})",
            "(= (meta (tsbfs2 (conj clojure.lang.PersistentQueue/EMPTY [\"s\" nil nil]) (with-meta [] {:a 1}))) {:a 1})",
            "(= (try (tsbfs2 [1 2 3] []) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [conj (fn [c & xs] (apply tsop c xs))] (try (tsbfs2 [1 2 3] []) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (tsbfs2 (conj clojure.lang.PersistentQueue/EMPTY 1) '(9)) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [conj (fn [c & xs] (apply tsop c xs))] (try (tsbfs2 (conj clojure.lang.PersistentQueue/EMPTY 1) '(9)) (catch Exception e [(str (type e)) (ex-message e)]))))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::TSLEVEL_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "tslevel shape never fused");
        let ran_after = super::TSLEVEL_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "tslevel shape never ran natively");
        // Non-queue/non-vector inits stay ordinary.
        for src in [
            "(= (try (tsbfs2 [1 2 3] []) (catch Exception e :thrown)) :thrown)",
            "(= (tsbfs2 nil []) [])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Near-miss loops decline every matcher arm.
        for src in [
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? acc) acc (recur (pop q) (conj acc 1))))) [])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? q) acc 42))) 42)",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek q) v 1] (if (nil? u) (recur (pop q) (conj acc \"#\")) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0))))))))) [\"1\" \"#\" \"#\"])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? q) acc (let [[x] (peek q)] (if (nil? x) (recur (pop q) (conj acc \"#\")) (recur (pop q) (conj acc (str x)))))))) [\"1\"])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek q)] u (if (nil? u) (recur (pop q) (conj acc \"#\")) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0))))))))) [\"1\" \"#\" \"#\"])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek q)] u)))) [1 nil nil])",
            "(= (loop [q clojure.lang.PersistentQueue/EMPTY acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? q) (recur (pop q) (conj acc \"#\")) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0)))))))) [])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY nil)] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) 42 (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0))))))))) 42)",
            "(= (try (let [q0 (conj clojure.lang.PersistentQueue/EMPTY nil)] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) (recur (pop acc) (conj acc \"#\")) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0))))))))) (catch IllegalStateException _ :err)) :err)",
            "(= (loop [q clojure.lang.PersistentQueue/EMPTY acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) (recur (pop q) (conj q \"#\")) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0)))))))) [])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY nil)] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) (recur (pop q) (conj acc u)) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0))))))))) [nil])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) (recur (pop q) (conj acc \"#\")) 42))))) 42)",
            "(= (loop [q clojure.lang.PersistentQueue/EMPTY acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) (recur (pop q) (conj acc \"#\")) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj q (str (nth u 0)))))))) [])",
            "(= (loop [q clojure.lang.PersistentQueue/EMPTY acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) (recur (pop q) (conj acc \"#\")) (recur (conj (pop acc) (nth u 1) (nth u 2)) (conj acc (str (nth u 0)))))))) [])",
            "(= (loop [q clojure.lang.PersistentQueue/EMPTY acc []] (if (empty? q) acc (let [u (peek q)] (if (nil? u) (recur (pop q) (conj acc \"#\")) (recur (conj (pop q) (nth acc 1) (nth u 2)) (conj acc (str (nth u 0)))))))) [])",
            "(= (let [q0 (conj clojure.lang.PersistentQueue/EMPTY [1 nil nil])] (loop [q q0 acc []] (if (empty? q) acc (let [u (peek acc)] (if (nil? u) (recur (pop q) (conj acc \"#\")) (recur (conj (pop q) (nth u 1) (nth u 2)) (conj acc (str (nth u 0))))))))) [\"#\"])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn ts_build_builds_natively() {
        // The recipe preorder build answers exactly; forced
        // ordinary (an `nth` wrapper breaks every bypassed site)
        // agrees everywhere, errors included.
        let mut eval = crate::boot();
        let before = super::TSBUILD_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::TSBUILD_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (defn ts-build [toks pos] \
                 (if (= (nth toks pos) \"#\") \
                   [nil (inc pos)] \
                   (let [v (Long/parseLong (nth toks pos)) \
                         [l p1] (ts-build toks (inc pos)) \
                         [r p2] (ts-build toks p1)] \
                     [[v l r] p2]))) \
               (def tsop nth))",
        )
        .unwrap();
        for src in [
            "(= (ts-build [\"1\" \"2\" \"#\" \"#\" \"3\" \"#\" \"#\"] 0) [[1 [2 nil nil] [3 nil nil]] 7])",
            "(= (ts-build [\"#\"] 0) [nil 1])",
            "(= (ts-build [\"1\" \"2\" \"4\" \"#\" \"#\" \"#\" \"3\" \"#\" \"5\" \"#\" \"#\"] 0) (with-redefs [nth (fn [c i] (tsop c i))] (ts-build [\"1\" \"2\" \"4\" \"#\" \"#\" \"#\" \"3\" \"#\" \"5\" \"#\" \"#\"] 0)))",
            "(= (ts-build [\"-7\" \"+8\" \"#\" \"#\" \"#\"] 0) (with-redefs [nth (fn [c i] (tsop c i))] (ts-build [\"-7\" \"+8\" \"#\" \"#\" \"#\"] 0)))",
            "(= (try (ts-build [\"1\" \"x\" \"#\" \"#\" \"#\"] 0) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [nth (fn [c i] (tsop c i))] (try (ts-build [\"1\" \"x\" \"#\" \"#\" \"#\"] 0) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (ts-build [[1 2]] 0) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [nth (fn [c i] (tsop c i))] (try (ts-build [[1 2]] 0) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (ts-build [] 0) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [nth (fn [c i] (tsop c i))] (try (ts-build [] 0) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (ts-build [\"1\"] 5) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [nth (fn [c i] (tsop c i))] (try (ts-build [\"1\"] 5) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (ts-build [\"1\"] -1) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [nth (fn [c i] (tsop c i))] (try (ts-build [\"1\"] -1) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (ts-build [\"1\"] \"0\") (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [nth (fn [c i] (tsop c i))] (try (ts-build [\"1\"] \"0\") (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (try (ts-build \"abc\" 0) (catch Exception e [(str (type e)) (ex-message e)])) (with-redefs [nth (fn [c i] (tsop c i))] (try (ts-build \"abc\" 0) (catch Exception e [(str (type e)) (ex-message e)]))))",
            "(= (with-redefs [ts-build (fn [t p] :other)] (ts-build [\"1\"] 0)) :other)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // A 500-deep left chain builds natively and exactly (the
        // ordinary leg would recurse just as deep).
        let mut toks: Vec<String> = (1..=500).map(|n| format!("\"{n}\"")).collect();
        toks.extend(vec!["\"#\"".to_owned(); 501]);
        let chain = format!("(ts-build [{}] 0)", toks.join(" "));
        let native = eval.eval_source(&chain).unwrap();
        let ordinary = eval
            .eval_source(&format!(
                "(with-redefs [nth (fn [c i] (tsop c i))] {chain})"
            ))
            .unwrap();
        assert_eq!(native.last(), ordinary.last());
        // Past the depth cap the native run declines to the
        // ordinary recursion with the same value.
        let mut deep: Vec<String> = (1..=1001).map(|n| format!("\"{n}\"")).collect();
        deep.extend(vec!["\"#\"".to_owned(); 1002]);
        let chain = format!("(ts-build [{}] 0)", deep.join(" "));
        let native = eval.eval_source(&chain).unwrap();
        let ordinary = eval
            .eval_source(&format!(
                "(with-redefs [nth (fn [c i] (tsop c i))] {chain})"
            ))
            .unwrap();
        assert_eq!(native.last(), ordinary.last());
        let after = super::TSBUILD_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "tsbuild shape never fused");
        let ran_after = super::TSBUILD_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "tsbuild shape never ran natively");
        // Near-miss builders decline every matcher arm.
        eval.eval_source(
            "(do (defn tsb-at [toks pos] (if (= (nth toks pos) \"@\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-at toks (inc pos)) [r p2] (tsb-at toks p1)] [[v l r] p2]))) \
             (defn tsb-num [toks pos] (if (= (nth toks pos) 0) [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-num toks (inc pos)) [r p2] (tsb-num toks p1)] [[v l r] p2]))) \
             (defn tsb-nil [toks pos] (if (= (nth toks pos) \"#\") nil (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-nil toks (inc pos)) [r p2] (tsb-nil toks p1)] [[v l r] p2]))) \
             (defn tsb-3 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos) 0] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-3 toks (inc pos)) [r p2] (tsb-3 toks p1)] [[v l r] p2]))) \
             (defn tsb-0 [toks pos] (if (= (nth toks pos) \"#\") [0 (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-0 toks (inc pos)) [r p2] (tsb-0 toks p1)] [[v l r] p2]))) \
             (defn tsb-1pos [toks pos] (if (= (nth toks pos) \"#\") [nil (inc toks)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-1pos toks (inc pos)) [r p2] (tsb-1pos toks p1)] [[v l r] p2]))) \
             (defn tsb-nt [toks pos] (if (= (nth toks toks) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-nt toks (inc pos)) [r p2] (tsb-nt toks p1)] [[v l r] p2]))) \
             (defn tsb-e42 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] 42)) \
             (defn tsb-2b [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-2b toks (inc pos))] [v l]))) \
             (defn tsb-dv [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [[[x] v] [(Long/parseLong (nth toks pos))] [l p1] (tsb-dv toks (inc pos)) [r p2] (tsb-dv toks p1)] [[v l r] p2]))) \
             (defn tsb-2f [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-2f toks (inc pos)) [r p2] (tsb-2f toks p1)] pos [[v l r] p2]))) \
             (defn tsb-v [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-v toks (inc pos)) [r p2] (tsb-v toks p1)] v))) \
             (defn tsb-3r [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-3r toks (inc pos)) [r p2] (tsb-3r toks p1)] [[v l r] p2 0]))) \
             (defn tsb-nv [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-nv toks (inc pos)) [r p2] (tsb-nv toks p1)] [v p2]))) \
             (defn tsb-n2 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-n2 toks (inc pos)) [r p2] (tsb-n2 toks p1)] [[v l] p2]))) \
             (defn tsb-sl [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-sl toks (inc pos)) [r p2] (tsb-sl toks p1)] [[l l r] p2]))) \
             (defn tsb-p1 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v 1 [l p1] (tsb-p1 toks (inc pos)) [r p2] (tsb-p1 toks p1)] [[v l r] p2]))) \
             (defn tsb-12 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (1 2) [l p1] (tsb-12 toks (inc pos)) [r p2] (tsb-12 toks p1)] [[v l r] p2]))) \
             (defn id2 ([x] x) ([x y] [x y])) \
             (defn tsb-id [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (id2 (nth toks pos)) [l p1] (tsb-id toks (inc pos)) [r p2] (tsb-id toks p1)] [[v l r] p2]))) \
             (defn tsb-rad [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos) 16) [l p1] (tsb-rad toks (inc pos)) [r p2] (tsb-rad toks p1)] [[v l r] p2]))) \
             (defn tsb-int [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Integer/parseInt (nth toks pos)) [l p1] (tsb-int toks (inc pos)) [r p2] (tsb-int toks p1)] [[v l r] p2]))) \
             (defn tsb-L1 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] [nil 1] [r p2] (tsb-L1 toks p1)] [[v l r] p2]))) \
             (defn tsb-L42 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (42 toks (inc pos)) [r p2] (tsb-L42 toks p1)] [[v l r] p2]))) \
             (defn tsb-L1a [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-L1a toks) [r p2] (tsb-L1a toks p1)] [[v l r] p2]))) \
             (defn tsb-Ltp [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-Ltp pos (inc pos)) [r p2] (tsb-Ltp toks p1)] [[v l r] p2]))) \
             (defn tsb-Lpt [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-Lpt toks (inc toks)) [r p2] (tsb-Lpt toks p1)] [[v l r] p2]))) \
             (defn tsb-R1 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-R1 toks (inc pos)) [r p2] [nil 2]] [[v l r] p2]))) \
             (defn tsb-R42 [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-R42 toks (inc pos)) [r p2] (42 toks p1)] [[v l r] p2]))) \
             (defn other ([t p] [nil 9]) ([t] [nil 0])) \
             (defn tsb-other [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-other toks (inc pos)) [r p2] (other toks p1)] [[v l r] p2]))) \
             (defn tsb-R1a [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-R1a toks (inc pos)) [r p2] (tsb-R1a toks)] [[v l r] p2]))) \
             (defn tsb-Rpt [toks pos] (if (= (nth toks pos) \"#\") [nil (inc pos)] (let [v (Long/parseLong (nth toks pos)) [l p1] (tsb-Rpt toks (inc pos)) [r p2] (tsb-Rpt toks toks)] [[v l r] p2]))) \
            )",
        )
        .unwrap();
        // Any string null token fuses (the source's own literal).
        let at_before = super::TSBUILD_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            eval.eval_source("(tsb-at [\"1\" \"@\" \"@\"] 0)")
                .unwrap()
                .last(),
            eval.eval_source("[[1 nil nil] 3]").unwrap().last(),
        );
        let at_after = super::TSBUILD_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            at_after > at_before,
            "a non-# null token never ran natively"
        );
        for src in [
            "(= (tsb-num [0] 0) [nil 1])",
            "(= (tsb-nil [\"#\"] 0) nil)",
            "(= (tsb-3 [\"#\"] 0) [nil 1 0])",
            "(= (tsb-0 [\"#\"] 0) [0 1])",
            "(= (tsb-e42 [\"1\"] 0) 42)",
            "(= (tsb-2b [\"1\" \"#\"] 0) [1 nil])",
            "(= (tsb-2f [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 3])",
            "(= (tsb-v [\"1\" \"#\" \"#\"] 0) 1)",
            "(= (tsb-3r [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 3 0])",
            "(= (tsb-nv [\"1\" \"#\" \"#\"] 0) [1 3])",
            "(= (tsb-n2 [\"1\" \"#\" \"#\"] 0) [[1 nil] 3])",
            "(= (tsb-sl [\"1\" \"#\" \"#\"] 0) [[nil nil nil] 3])",
            "(= (tsb-p1 [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 3])",
            "(= (tsb-id [\"1\" \"#\" \"#\"] 0) [[\"1\" nil nil] 3])",
            "(= (tsb-rad [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 3])",
            "(= (tsb-int [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 3])",
            "(= (tsb-L1 [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 2])",
            "(= (tsb-R1 [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 2])",
            "(= (tsb-other [\"1\" \"#\" \"#\"] 0) [[1 nil nil] 9])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        for src in [
            "(tsb-1pos [\"#\"] 0)",
            "(tsb-dv [\"1\" \"#\"] 0)",
            "(tsb-nt [\"#\"] 0)",
            "(tsb-12 [\"1\" \"#\" \"#\"] 0)",
            "(tsb-L42 [\"1\" \"#\" \"#\"] 0)",
            "(tsb-L1a [\"1\" \"#\" \"#\"] 0)",
            "(tsb-Ltp [\"1\" \"#\" \"#\"] 0)",
            "(tsb-Lpt [\"1\" \"#\" \"#\"] 0)",
            "(tsb-R42 [\"1\" \"#\" \"#\"] 0)",
            "(tsb-R1a [\"1\" \"#\" \"#\"] 0)",
            "(tsb-Rpt [\"1\" \"#\" \"#\"] 0)",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
    }

    #[test]
    fn memo_pure_op_allowlists_pure_core() {
        // Every allowlisted op matches its own pattern line;
        // anything else declines.
        for op in [
            "+", "-", "*", "/", "inc", "dec", "quot", "rem", "mod", "=", "not=", "<", ">", "<=",
            ">=", "==", "not", "nil?", "count", "get", "nth", "str", "conj", "assoc",
        ] {
            assert!(super::memo_pure_op(op), "{op}");
        }
        for op in ["swap!", "reset!", "println", "rand", "assoc!", "deref"] {
            assert!(!super::memo_pure_op(op), "{op}");
        }
    }

    #[test]
    fn memo_rec_covers_probe_edges() {
        // Defaults decline the shape; a past-capacity table, a
        // rebound op, and a foreign native stay ordinary.
        let mut eval = crate::boot();
        for src in [
            "(= (do (defn mfibd [n & {:keys [k] :or {k 0}}] (if (< n 2) (+ n k) (+ (mfibd (- n 1)) (mfibd (- n 2))))) (mfibd 10)) 55)",
            "(= (do (defn mf [n] (if (< n 2) n (+ (mf (- n 1)) (mf (- n 2))))) (def redop +) (with-redefs [+ (fn [a b] (redop a b))] (mf 10))) 55)",
            // A collection or a long string arg keys no memo: the
            // calls run ordinary, answering alike.
            "(= (do (defn mtv [t n] (if (< n 2) (count t) (+ (mtv t (- n 1)) (mtv t (- n 2))))) (mtv [1 2 3] 15)) 2961)",
            "(= (do (defn mls [s n] (if (< n 2) (count s) (+ (mls s (- n 1)) (mls s (- n 2))))) (mls (apply str (repeat 70 \"x\")) 15)) 69090)",
            "(= (do (defn mss [s n] (if (< n 2) (count s) (+ (mss s (- n 1)) (mss s (- n 2))))) (mss \"abc\" 15)) 2961)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // A direct call outside clojure.core is not a pure op.
        let func: std::sync::Arc<crate::ext::NativeImpl> =
            std::sync::Arc::new(|_, _| Ok(Value::Nil));
        let call = crate::expr::DirectCall {
            var: clj_value::Var {
                id: 7,
                sym: clj_value::Symbol::new(Some("user"), "foo"),
            },
            expect: std::sync::Arc::new(crate::ext::NativeFn {
                id: 7,
                display: crate::ext::DisplayName::shared("user/foo"),
                func: crate::ext::NativeTarget::Dyn(std::sync::Arc::clone(&func)),
                owned: None,
                meta: None,
                fast: crate::ext::FastArith::None,
                compiled: None,
            }),
            func: crate::ext::NativeTarget::Dyn(func),
            owned: None,
            fast: crate::ext::FastArith::None,
            args: Vec::new(),
            span: clj_reader::Span::new(1, 1),
        };
        let mut w = super::MemoWalk {
            sites: Vec::new(),
            var: None,
            calls: 0,
        };
        assert!(!super::memo_walk_native(&call, &mut w));
        // Destructured params unpack through the bind step.
        assert_eq!(
            eval.eval_source("(do (defn mfp [[a b]] (if (zero? a) b (+ (mfp [(dec a) b]) (mfp [(dec a) b])))) (mfp [3 5]))")
                .unwrap()
                .last(),
            Some(&Value::Int(40)),
        );
        // Past 4096 entries the table disables: later calls run
        // the ordinary body with the same answers.
        eval.eval_source("(defn mid [n] (if (< n 2) n (+ (mid (quot n 2)) (mid (quot n 2)))))")
            .unwrap();
        // Outermost misses never insert (only shared inner calls
        // do), so the fill ranges past twice the capacity.
        eval.eval_source("(doall (map mid (range 10000)))").unwrap();
        assert_eq!(
            eval.eval_source("(mid 100)").unwrap().last(),
            Some(&Value::Int(64)),
        );
    }

    #[test]
    fn memo_rec_skips_helpers() {
        // Only true self-recursion memoizes: a fn calling one
        // helper twice (never itself) stays ordinary, even when
        // the helper reads mutable state.
        let mut eval = crate::boot();
        eval.eval_source(
            "(do (def ^:const MOD (bit-shift-left 1 31))                (defn- gen-draw [rng upper]                  (let [nr (mod (+ (* 1103515245 @rng) 12345) MOD)]                    (reset! rng nr)                    (mod nr upper)))                (defn- gen-select [pop fit total rng]                  (if (zero? total)                    (vec (nth pop (gen-draw rng (count pop))))                    (let [w (gen-draw rng total)]                      (loop [i 0 acc 0]                        (let [na (+ acc (nth fit i))]                          (if (< w na)                            (vec (nth pop i))                            (recur (inc i) na))))))))",
        )
        .unwrap();
        let v = eval
            .eval_source(
                "(let [rng (atom 42) pop [[1 2] [3 4] [5 6]] fit [10 20 30]]                    [(gen-select pop fit 60 rng) (gen-select pop fit 60 rng)])",
            )
            .unwrap();
        let w = eval.eval_source("[[3 4] [5 6]]").unwrap();
        assert_eq!(v.last(), w.last());
    }

    #[test]
    fn mapv_inline_nests_fns() {
        // mapv/mapv-multi inline bodies with nested fns (dot
        // products, matrix nests, two-collection walks); effects
        // run in order, exotic nests stay ordinary.
        let mut eval = crate::boot();
        for src in [
            "(= (mapv (fn [j] (* 2.0 (reduce + (map (fn [i] (* i j)) (range 4))))) (range 3)) [0.0 12.0 24.0])",
            "(= (mapv (fn [i] (mapv (fn [j] (+ (* i 10) j)) (range 3))) (range 2)) [[0 1 2] [10 11 12]])",
            "(= (mapv (fn [a b] (+ a (* 2 b))) [1 2] [10 20]) [21 42])",
            "(= (mapv (fn [r c] (reduce + (map (fn [k] (* (nth r k) (nth c k))) (range 2)))) [[1.0 2.0] [3.0 4.0]] [[5.0 6.0] [7.0 8.0]]) [17.0 53.0])",
            "(= (do (def nlog (atom [])) (mapv (fn [j] (reduce + (map (fn [i] (do (swap! nlog conj [j i]) (* i j))) (range 2)))) (range 2)) @nlog) [[0 0] [0 1] [1 0] [1 1]])",
            "(= (mapv (fn [j] (try (reduce + (map (fn [i] (quot i j)) (range 1 3))) (catch ArithmeticException _ :div0))) [4 0]) [0 :div0])",
            "(= (do (def nmapv mapv) (with-redefs [mapv (fn [f c] (nmapv f c))] (mapv (fn [j] (reduce + (map (fn [i] (* i j)) (range 3)))) (range 2)))) [0 3])",
            "(= (do (defn ncap [f b coll] (mapv (fn [c] ((fn [] (reduce f b c)))) coll)) (ncap + 0 [[1 2] [3 4] [5]])) [3 7 5])",
            "(= (do (defn nfut [f b coll] (mapv (fn [c] (future (reduce f b c))) coll)) (mapv deref (nfut + 0 [[1 2] [3 4]]))) [3 7])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn kd_visit_searches_natively() {
        // The recipe shape visits, prunes, and reports exactly;
        // exotic nodes fall back per node (forced ordinary via
        // `with-redefs` agrees everywhere).
        let mut eval = crate::boot();
        let before = super::KD_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        let ran_before = super::KD_RAN.load(std::sync::atomic::Ordering::Relaxed);
        eval.eval_source(
            "(do (defn kd-d [lo hi rl rh] (or (and (some? hi) (< hi rl)) (and (some? lo) (> lo rh)))) \
             (defn kd-i [lo hi rl rh] (and (some? lo) (some? hi) (>= lo rl) (<= hi rh))) \
             (defn kd-r [node] (if (:leaf node) [(:pt node)] (vec (concat (kd-r (:left node)) (kd-r (:right node)))))) \
             (defn kd-v [node qxl qxr qyl qyh xlo xhi ylo yhi] \
               (cond (or (kd-d xlo xhi qxl qxr) (kd-d ylo yhi qyl qyh)) [] \
                     (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) (kd-r node) \
                     (:leaf node) (let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                     :else (let [s2 (* 2 (:split node))] \
                             (if (zero? (:axis node)) \
                               (vec (concat (kd-v (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                                            (kd-v (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
                               (vec (concat (kd-v (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                                            (kd-v (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi))))))) \
             (def kd-tree {:leaf false :axis 0 :split 5 \
                           :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}) \
             (def kd-oc <))",
        )
        .unwrap();
        for src in [
            "(= (kd-v kd-tree 0 20 0 20 nil nil nil nil) [[3 7] [8 1]])",
            "(= (kd-v kd-tree 0 10 0 20 nil nil nil nil) [[3 7]])",
            "(= (kd-v kd-tree 100 200 100 200 nil nil nil nil) [])",
            "(= (kd-v kd-tree 0 20 0 20 0 20 0 20) [[3 7] [8 1]])",
            "(= (kd-v nil 0 20 0 20 100 200 100 200) [])",
            "(= (kd-v {:leaf 1 :pt [3 7]} 0 20 0 20 nil nil nil nil) [[3 7]])",
            "(= (kd-v {:leaf true :pt (quote (3 7))} 0 20 0 20 nil nil nil nil) [[3 7]])",
            "(= (kd-v (sorted-map :leaf true :pt [3 7]) 0 20 0 20 nil nil nil nil) [[3 7]])",
            "(= (with-redefs [< (fn [a b] (kd-oc a b))] (kd-v kd-tree 0 20 0 20 nil nil nil nil)) [[3 7] [8 1]])",
            "(= (do (defn kd-d2 ([x] :one) ([lo hi rl rh] (or (and (some? hi) (< hi rl)) (and (some? lo) (> lo rh))))) \
                 (defn kd-v2 [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-d2 xlo xhi qxl qxr) (kd-d2 ylo yhi qyl qyh)) [] \
                         (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) (let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                         :else (let [s2 (* 2 (:split node))] \
                                 (if (zero? (:axis node)) \
                                   (vec (concat (kd-v2 (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                                                (kd-v2 (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
                                   (vec (concat (kd-v2 (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                                                (kd-v2 (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi))))))) \
                 (kd-v2 kd-tree 0 20 0 20 nil nil nil nil)) [[3 7] [8 1]])",
            "(= (do (defn kd-d3 [lo hi rl rh] false) \
                 (defn kd-v3 [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-d3 xlo xhi qxl qxr) (kd-d3 ylo yhi qyl qyh)) [] \
                         (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) (let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                         :else (let [s2 (* 2 (:split node))] \
                                 (if (zero? (:axis node)) \
                                   (vec (concat (kd-v3 (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                                                (kd-v3 (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
                                   (vec (concat (kd-v3 (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                                                (kd-v3 (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi))))))) \
                 (kd-v3 kd-tree 0 10 0 20 nil nil nil nil)) [[3 7]])",
            "(= (kd-v kd-tree 0 20 0 20 nil nil nil nil) (with-redefs [kd-d (fn [lo hi rl rh] false)] (kd-v kd-tree 0 20 0 20 nil nil nil nil)))",
            "(= (do (defn kd-vm [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-d xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) [] \
                         (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) (let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                         :else (let [s2 (* 2 (:split node))] \
                                 (if (zero? (:axis node)) \
                                   (vec (concat (kd-vm (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                                                (kd-vm (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
                                   (vec (concat (kd-vm (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                                                (kd-vm (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi))))))) \
                 (kd-vm kd-tree 0 20 0 20 nil nil nil nil)) [[3 7] [8 1]])",
            "(= (do (defn kd-vq [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-d xlo xhi qxl qxr) (kd-d ylo yhi qyl qyh)) [] \
                         (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) (let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                         :else (let [s2 (* 2 (:split node))] \
                                 (if (zero? (:axis node)) \
                                   (vec (concat (kd-vq (:left node) qxr qxl qyl qyh xlo s2 ylo yhi) \
                                                (kd-vq (:right node) qxr qxl qyl qyh (inc s2) xhi ylo yhi))) \
                                   (vec (concat (kd-vq (:left node) qxr qxl qyl qyh xlo xhi ylo s2) \
                                                (kd-vq (:right node) qxr qxl qyl qyh xlo xhi (inc s2) yhi))))))) \
                 (kd-vq kd-tree 0 20 0 20 nil nil nil nil)) [])",
            "(= (do (defn kd-vl [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-d xlo xhi qxl qxr) (kd-d ylo yhi qyl qyh)) [] \
                         (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) (let [[x y z] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                         :else (let [s2 (* 2 (:split node))] \
                                 (if (zero? (:axis node)) \
                                   (vec (concat (kd-vl (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                                                (kd-vl (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
                                   (vec (concat (kd-vl (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                                                (kd-vl (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi))))))) \
                 (kd-vl kd-tree 0 20 0 20 nil nil nil nil)) [[3 7] [8 1]])",
            "(= (do (defn kd-d5 [a b c] :three) \
                 (defn kd-v5 [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-d5 xlo xhi qxl qxr) (kd-d5 ylo yhi qyl qyh)) [] \
                         (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) (let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                         :else (let [s2 (* 2 (:split node))] \
                                 (if (zero? (:axis node)) \
                                   (vec (concat (kd-v5 (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                                                (kd-v5 (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
                                   (vec (concat (kd-v5 (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                                                (kd-v5 (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi))))))) \
                 (try (kd-v5 kd-tree 0 20 0 20 nil nil nil nil) (catch Exception e :thrown))) :thrown)",
            "(= (do (defn kd-v6 [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-d xlo xhi qxl qxr) (kd-d ylo yhi qyl qyh)) [] \
                         (and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh) true) (kd-r node) \
                         (:leaf node) (let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] [])) \
                         :else (let [s2 (* 2 (:split node))] \
                                 (if (zero? (:axis node)) \
                                   (vec (concat (kd-v6 (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                                                (kd-v6 (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
                                   (vec (concat (kd-v6 (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                                                (kd-v6 (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi))))))) \
                 (kd-v6 kd-tree 0 20 0 20 nil nil nil nil)) [[3 7] [8 1]])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Exotic shapes throw exactly where ordinary throws (the
        // fallback runs the ordinary body).
        for src in [
            "(kd-v 42 0 20 0 20 nil nil nil nil)",
            "(kd-v {:leaf false :axis 0 :split \"s\" :left nil :right nil} 0 20 0 20 nil nil nil nil)",
            "(kd-v {:leaf false :axis nil :split 5 :left nil :right nil} 0 20 0 20 nil nil nil nil)",
            "(kd-v {:leaf true :pt [3]} 0 20 0 20 nil nil nil nil)",
            "(kd-v {:leaf false :axis 0 :split 5 :left nil :right {:leaf true :pt [8 1]}} 0 20 0 20 nil nil nil nil)",
            "(kd-v {:leaf false :axis 0 :split 4611686018427387904 :left nil :right nil} 0 20 0 20 nil nil nil nil)",
            "(kd-v {:leaf true :pt [4611686018427387904 1]} 0 200 0 200 nil nil nil nil)",
            "(kd-v kd-tree \"x\" 20 0 20 nil nil nil nil)",
            "(kd-v kd-tree 0 20 0 20 \"x\" nil nil nil)",
            "(kd-v 42 0 20 0 20 0 20 0 20)",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
        // A redefined self var runs the stale body ordinarily (the
        // recursion follows the var to the marker).
        assert_eq!(
            eval.eval_source("(do (def kd-v-orig kd-v) (defn kd-v [a b c d e f g h i] [:marker]) (= (kd-v-orig kd-tree 0 20 0 20 nil nil nil nil) [:marker :marker]))")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        let after = super::KD_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "kd shape never fused");
        let ran_after = super::KD_RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ran_after > ran_before, "kd shape never ran natively");
    }

    /// The canonical kd helpers (disjoint, inside, report).
    const KD_HELPERS_277: &str = "(defn kd-d [lo hi rl rh] (or (and (some? hi) (< hi rl)) (and (some? lo) (> lo rh)))) (defn kd-i [lo hi rl rh] (and (some? lo) (some? hi) (>= lo rl) (<= hi rh))) (defn kd-r [node] (if (:leaf node) [(:pt node)] (vec (concat (kd-r (:left node)) (kd-r (:right node))))))";
    /// The canonical kd prune/inside tests.
    const KD_T1_277: &str = "(or (kd-d xlo xhi qxl qxr) (kd-d ylo yhi qyl qyh))";
    const KD_T2_277: &str = "(and (kd-i xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh))";
    /// The canonical kd point leaf.
    const KD_LEAF_277: &str =
        "(let [[x y] (:pt node)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] []))";

    /// The canonical kd split visit over self-call name.
    fn kd_else_277(name: &str) -> String {
        format!(
            "(let [s2 (* 2 (:split node))] (if (zero? (:axis node)) \
             (vec (concat ({name} (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) \
                              ({name} (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi))) \
             (vec (concat ({name} (:left node) qxl qxr qyl qyh xlo xhi ylo s2) \
                              ({name} (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi)))))"
        )
    }

    /// A kd-visit skeleton over tests, report, leaf, and else.
    fn kd_defn_277(
        name: &str,
        t1: &str,
        t2: &str,
        rep: &str,
        t3: &str,
        leaf: &str,
        els: &str,
    ) -> String {
        format!(
            "(defn {name} [node qxl qxr qyl qyh xlo xhi ylo yhi] \
             (cond {t1} [] {t2} {rep} {t3} {leaf} :else {els}))"
        )
    }

    /// The canonical kd-visit skeleton with one part replaced.
    fn kd_canon_277(name: &str) -> String {
        kd_defn_277(
            name,
            KD_T1_277,
            KD_T2_277,
            "(kd-r node)",
            "(:leaf node)",
            KD_LEAF_277,
            &kd_else_277(name),
        )
    }

    #[test]
    fn kd_field_axis_declines_277() {
        // Near-miss fields and axis tests decline (a disjoint query
        // answers `[]` without visiting).
        let mut eval = crate::boot();
        eval.eval_source(KD_HELPERS_277).unwrap();
        let tree = "{:leaf false :axis 0 :split 5 :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}";
        // A disjoint query: `[100 200]` never meets `[0 10]`.
        let disj = |name: &str| format!("(= ({name} {tree} 100 200 100 200 0 10 0 10) [])");
        // A covering query for tests that fall through (prune hits
        // answer `[]`, the rest report both points).
        let prune = |name: &str| format!("(= ({name} {tree} 0 10 0 10 0 10 0 10) [])");
        let report = |name: &str| format!("(= ({name} {tree} 0 10 0 10 0 10 0 10) [[3 7] [8 1]])");
        for (defn_src, call_src) in [
            // Fields: shapes, heads, arities, and slots.
            (
                kd_defn_277(
                    "kf1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x y] 42] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] []))",
                    &kd_else_277("kf1"),
                ),
                disj("kf1"),
            ),
            (
                kd_defn_277(
                    "kf2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x y] (node :pt)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] []))",
                    &kd_else_277("kf2"),
                ),
                disj("kf2"),
            ),
            (
                kd_defn_277(
                    "kf3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x y] (:pt node :dflt)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] []))",
                    &kd_else_277("kf3"),
                ),
                disj("kf3"),
            ),
            (
                kd_defn_277(
                    "kf4",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x y] (:pt qxl)] (if (and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh)) [[x y]] []))",
                    &kd_else_277("kf4"),
                ),
                disj("kf4"),
            ),
            // Axis calls: shapes, vars, arities, and slots.
            (
                kd_defn_277(
                    "kx1",
                    "(or 42 (kd-d ylo yhi qyl qyh))",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kx1"),
                ),
                prune("kx1"),
            ),
            (
                kd_defn_277(
                    "kx2",
                    "(or ((fn [a b c d] true) xlo xhi qxl qxr) (kd-d ylo yhi qyl qyh))",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kx2"),
                ),
                prune("kx2"),
            ),
            (
                kd_defn_277(
                    "kx3",
                    "(or (kd-d xlo xhi qxl qxr) (kd-i ylo yhi qyl qyh))",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kx3"),
                ),
                prune("kx3"),
            ),
            (
                kd_defn_277(
                    "kx4",
                    "(or (kd-d xlo xhi qxl) (kd-d ylo yhi qyl qyh))",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kx4"),
                ),
                "ERR".to_string(),
            ),
            (
                kd_defn_277(
                    "kx5",
                    "(or (kd-d 0 xhi qxl qxr) (kd-d ylo yhi qyl qyh))",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kx5"),
                ),
                report("kx5"),
            ),
            (
                kd_defn_277(
                    "kx6",
                    "(or (kd-d ylo yhi qxl qxr) (kd-d ylo yhi qyl qyh))",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kx6"),
                ),
                report("kx6"),
            ),
            // Axis tests: terminals and arities.
            (
                kd_defn_277(
                    "kt1",
                    "(let [g (kd-d xlo xhi qxl qxr)] (if g g g))",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kt1"),
                ),
                report("kt1"),
            ),
            (
                kd_defn_277(
                    "kt2",
                    "(kd-d xlo xhi qxl qxr)",
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &kd_else_277("kt2"),
                ),
                report("kt2"),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            if call_src == "ERR" {
                assert!(
                    eval.eval_source(&format!("(kx4 {tree} 0 10 0 10 0 10 0 10)"))
                        .is_err(),
                    "{defn_src}"
                );
            } else {
                assert_eq!(
                    eval.eval_source(&call_src).unwrap().last(),
                    Some(&Value::Bool(true)),
                    "{defn_src} / {call_src}"
                );
            }
        }
    }

    #[test]
    fn kd_leaf_declines_277() {
        // Near-miss point leaves decline (a disjoint query answers
        // `[]` without visiting).
        let mut eval = crate::boot();
        eval.eval_source(KD_HELPERS_277).unwrap();
        let tree = "{:leaf false :axis 0 :split 5 :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}";
        let disj = |name: &str| format!("(= ({name} {tree} 100 200 100 200 0 10 0 10) [])");
        let leaf = |init: &str, test: &str, then: &str, els: &str| {
            format!("(let [[x y] {init}] (if {test} {then} {els}))")
        };
        let axes = "(and (<= qxl (* 2 x) qxr) (<= qyl (* 2 y) qyh))";
        for (defn_src, call_src) in [
            // Axis checks: slots, multipliers, and locals.
            (
                kd_defn_277(
                    "kl1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf(
                        "(:pt node)",
                        "(and (<= qxr (* 2 x) qxr) (<= qyl (* 2 y) qyh))",
                        "[[x y]]",
                        "[]",
                    ),
                    &kd_else_277("kl1"),
                ),
                disj("kl1"),
            ),
            (
                kd_defn_277(
                    "kl2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf(
                        "(:pt node)",
                        "(and (<= qxl (* 3 x) qxr) (<= qyl (* 2 y) qyh))",
                        "[[x y]]",
                        "[]",
                    ),
                    &kd_else_277("kl2"),
                ),
                disj("kl2"),
            ),
            (
                kd_defn_277(
                    "kl3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf(
                        "(:pt node)",
                        "(and (<= qxl (* 2 qxl) qxr) (<= qyl (* 2 y) qyh))",
                        "[[x y]]",
                        "[]",
                    ),
                    &kd_else_277("kl3"),
                ),
                disj("kl3"),
            ),
            (
                kd_defn_277(
                    "kl4",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf(
                        "(:pt node)",
                        "(and (<= qxl 42 qxr) (<= qyl (* 2 y) qyh))",
                        "[[x y]]",
                        "[]",
                    ),
                    &kd_else_277("kl4"),
                ),
                disj("kl4"),
            ),
            // Emits: hits and misses.
            (
                kd_defn_277(
                    "ke1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf("(:pt node)", axes, "42", "[]"),
                    &kd_else_277("ke1"),
                ),
                disj("ke1"),
            ),
            (
                kd_defn_277(
                    "ke2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf("(:pt node)", axes, "[]", "[]"),
                    &kd_else_277("ke2"),
                ),
                disj("ke2"),
            ),
            (
                kd_defn_277(
                    "ke3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf("(:pt node)", axes, "[[42 y]]", "[]"),
                    &kd_else_277("ke3"),
                ),
                disj("ke3"),
            ),
            (
                kd_defn_277(
                    "ke4",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf("(:pt node)", axes, "[[y x]]", "[]"),
                    &kd_else_277("ke4"),
                ),
                disj("ke4"),
            ),
            (
                kd_defn_277(
                    "ke5",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf("(:pt node)", axes, "[[x y]]", "42"),
                    &kd_else_277("ke5"),
                ),
                disj("ke5"),
            ),
            (
                kd_defn_277(
                    "ke6",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf("(:pt node)", axes, "[[x y]]", "[42]"),
                    &kd_else_277("ke6"),
                ),
                disj("ke6"),
            ),
            // Leaf shapes: lets, bodies, and tests.
            (
                kd_defn_277(
                    "ks1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "42",
                    &kd_else_277("ks1"),
                ),
                disj("ks1"),
            ),
            (
                kd_defn_277(
                    "ks2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [x 1] x)",
                    &kd_else_277("ks2"),
                ),
                disj("ks2"),
            ),
            (
                kd_defn_277(
                    "ks3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x] (:pt node)] x)",
                    &kd_else_277("ks3"),
                ),
                disj("ks3"),
            ),
            (
                kd_defn_277(
                    "ks4",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x y & r] (:pt node)] x)",
                    &kd_else_277("ks4"),
                ),
                disj("ks4"),
            ),
            (
                kd_defn_277(
                    "ks5",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x y] (:pt node)] 1 2)",
                    &kd_else_277("ks5"),
                ),
                disj("ks5"),
            ),
            (
                kd_defn_277(
                    "ks6",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    "(let [[x y] (:pt node)] 42)",
                    &kd_else_277("ks6"),
                ),
                disj("ks6"),
            ),
            (
                kd_defn_277(
                    "ks7",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf("(:pt node)", "42", "[[x y]]", "[]"),
                    &kd_else_277("ks7"),
                ),
                disj("ks7"),
            ),
            // Both axes over one slot.
            (
                kd_defn_277(
                    "ks8",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    &leaf(
                        "(:pt node)",
                        "(and (<= qxl (* 2 x) qxr) (<= qyl (* 2 x) qyh))",
                        "[[x y]]",
                        "[]",
                    ),
                    &kd_else_277("ks8"),
                ),
                disj("ks8"),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(&call_src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call_src}"
            );
        }
        // The canonical skeleton fuses and visits.
        eval.eval_source(&kd_canon_277("kcanon")).unwrap();
        assert_eq!(
            eval.eval_source(&format!(
                "(= (kcanon {tree} 0 10 0 10 0 10 0 10) [[3 7] [8 1]])"
            ))
            .unwrap()
            .last(),
            Some(&Value::Bool(true)),
        );
    }

    #[test]
    fn kd_arm_else_declines_277() {
        // Near-miss arms and split visits decline.
        let mut eval = crate::boot();
        eval.eval_source(KD_HELPERS_277).unwrap();
        let tree = "{:leaf false :axis 0 :split 5 :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}";
        let disj = |name: &str| format!("(= ({name} {tree} 100 200 100 200 0 10 0 10) [])");
        // A split visit over arm bodies.
        let els = |arm0: &str, arm1: &str| {
            format!("(let [s2 (* 2 (:split node))] (if (zero? (:axis node)) {arm0} {arm1}))")
        };
        let canon0 = "(vec (concat (KC (:left node) qxl qxr qyl qyh xlo s2 ylo yhi) (KC (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi)))";
        let canon1 = "(vec (concat (KC (:left node) qxl qxr qyl qyh xlo xhi ylo s2) (KC (:right node) qxl qxr qyl qyh xlo xhi (inc s2) yhi)))";
        let arm = |name: &str, template: &str| template.replace("KC", name);
        // A child call over kid and bounds.
        let child = |name: &str, kid: &str, b: &str| format!("({name} {kid} qxl qxr qyl qyh {b})");
        for (defn_src, call_src) in [
            // Arm children: shapes, vars, arities, and queries.
            (
                kd_defn_277(
                    "ka1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &arm("ka1", canon0).replacen("(:left node)", "42", 1),
                        &arm("ka1", canon1),
                    ),
                ),
                disj("ka1"),
            ),
            (
                kd_defn_277(
                    "ka2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} ((fn [a b c d e f g h i] a) (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi)))",
                            child("ka2", "(:left node)", "xlo s2 ylo yhi")
                        ),
                        &arm("ka2", canon1),
                    ),
                ),
                disj("ka2"),
            ),
            (
                kd_defn_277(
                    "ka3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} (kd-r (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi)))",
                            child("ka3", "(:left node)", "xlo s2 ylo yhi")
                        ),
                        &arm("ka3", canon1),
                    ),
                ),
                disj("ka3"),
            ),
            (
                kd_defn_277(
                    "ka4",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        "(vec (concat (ka4 (:left node)) (ka4 (:right node) qxl qxr qyl qyh (inc s2) xhi ylo yhi)))",
                        &arm("ka4", canon1),
                    ),
                ),
                disj("ka4"),
            ),
            (
                kd_defn_277(
                    "ka5",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} {}))",
                            child("ka5", "(:left node)", "xlo s2 ylo yhi").replacen(
                                "qxl qxr qyl qyh",
                                "xlo qxr qyl qyh",
                                1
                            ),
                            child("ka5", "(:right node)", "(inc s2) xhi ylo yhi")
                        ),
                        &arm("ka5", canon1),
                    ),
                ),
                disj("ka5"),
            ),
            // Arm bounds: slots and increments.
            (
                kd_defn_277(
                    "kb1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} {}))",
                            child("kb1", "(:left node)", "qxl s2 ylo yhi"),
                            child("kb1", "(:right node)", "(inc s2) xhi ylo yhi")
                        ),
                        &arm("kb1", canon1),
                    ),
                ),
                disj("kb1"),
            ),
            (
                kd_defn_277(
                    "kb2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} {}))",
                            child("kb2", "(:left node)", "42 s2 ylo yhi"),
                            child("kb2", "(:right node)", "(inc s2) xhi ylo yhi")
                        ),
                        &arm("kb2", canon1),
                    ),
                ),
                disj("kb2"),
            ),
            (
                kd_defn_277(
                    "kc4",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} 42))",
                            child("kc4", "(:left node)", "xlo s2 ylo yhi")
                        ),
                        &arm("kc4", canon1),
                    ),
                ),
                disj("kc4"),
            ),
            // Arm shapes: `vec` over `concat` pairs.
            // (Non-`vec`/`concat` arm0 declines in `kd_self_var` first;
            // not repeated.)
            (
                kd_defn_277(
                    "kc3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat 42 {}))",
                            child("kc3", "(:right node)", "(inc s2) xhi ylo yhi")
                        ),
                        &arm("kc3", canon1),
                    ),
                ),
                disj("kc3"),
            ),
            // Bound slots: increments and fresh locals.
            (
                kd_defn_277(
                    "ko1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} {}))",
                            child("ko1", "(:left node)", "(inc 42) s2 ylo yhi"),
                            child("ko1", "(:right node)", "(inc s2) xhi ylo yhi")
                        ),
                        &arm("ko1", canon1),
                    ),
                ),
                disj("ko1"),
            ),
            (
                kd_defn_277(
                    "ko2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &arm("ko2", canon0),
                        &format!(
                            "(vec (concat {} {}))",
                            child("ko2", "(:left node)", "xlo xhi ylo s2"),
                            child("ko2", "(:right node)", "xlo xhi (inc xlo) yhi")
                        ),
                    ),
                ),
                disj("ko2"),
            ),
            (
                kd_defn_277(
                    "ko3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &els(
                        &format!(
                            "(vec (concat {} {}))",
                            child("ko3", "(:left node)", "(inc xlo) s2 ylo yhi"),
                            child("ko3", "(:right node)", "(inc s2) xhi ylo yhi")
                        ),
                        &arm("ko3", canon1),
                    ),
                ),
                disj("ko3"),
            ),
            // Split visits: lets, inits, bodies, and tests.
            (
                kd_defn_277(
                    "kv2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &format!(
                        "(let [s2 (* 2 (:split node)) t 1] {})",
                        "(if (zero? (:axis node)) ARM0 ARM1)"
                    )
                    .replace("ARM0", &arm("kv2", canon0))
                    .replace("ARM1", &arm("kv2", canon1)),
                ),
                disj("kv2"),
            ),
            (
                kd_defn_277(
                    "kv3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    &format!(
                        "(let [s2 (* 3 (:split node))] {})",
                        "(if (zero? (:axis node)) ARM0 ARM1)"
                    )
                    .replace("ARM0", &arm("kv3", canon0))
                    .replace("ARM1", &arm("kv3", canon1)),
                ),
                disj("kv3"),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(&call_src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call_src}"
            );
        }
    }

    #[test]
    fn kd_visit_self_declines_277() {
        // Near-miss visit nests and self vars decline.
        let mut eval = crate::boot();
        eval.eval_source(KD_HELPERS_277).unwrap();
        let tree = "{:leaf false :axis 0 :split 5 :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}";
        let disj = |name: &str| format!("(= ({name} {tree} 100 200 100 200 0 10 0 10) [])");
        // A hand-written visit nest (cond cannot spell these).
        let nest = |e1: &str, r1: &str| format!("(if {t1} {e1} {r1})", t1 = KD_T1_277);
        let nest2 = |e2: &str, r2: &str| format!("(if {t2} {e2} {r2})", t2 = KD_T2_277);
        let nest3 = |leaf: &str, els: &str| format!("(if (:leaf node) {leaf} {els})");
        for (defn_src, call_src) in [
            // Visit nests: arities, bodies, and branches.
            (
                "(defn kvn1 [n a b c d e f g h] (if 1 2 3) 4)".to_string(),
                "(= (kvn1 0 0 0 0 0 0 0 0 0) 4)".to_string(),
            ),
            (
                format!(
                    "(defn kvn2 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "42",
                        &nest2("(kd-r node)", &nest3(KD_LEAF_277, &kd_else_277("kvn2")))
                    )
                ),
                format!("(= (kvn2 {tree} 100 200 100 200 0 10 0 10) 42)"),
            ),
            (
                format!(
                    "(defn kvn3 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[42]",
                        &nest2("(kd-r node)", &nest3(KD_LEAF_277, &kd_else_277("kvn3")))
                    )
                ),
                format!("(= (kvn3 {tree} 100 200 100 200 0 10 0 10) [42])"),
            ),
            (
                format!(
                    "(defn kvn4 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest("[]", "42")
                ),
                disj("kvn4"),
            ),
            (
                format!(
                    "(defn kvn5 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest("[]", &nest2("(kd-r node)", "42"))
                ),
                disj("kvn5"),
            ),
            (
                format!(
                    "(defn kvn6 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest("[]", &nest2("(kd-r node)", &nest3(KD_LEAF_277, "42")))
                ),
                disj("kvn6"),
            ),
            (
                format!(
                    "(defn kvn7 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[]",
                        &nest2("(kd-r node)", &nest3(KD_LEAF_277, "(if node 1 nil)"))
                    )
                ),
                disj("kvn7"),
            ),
            (
                format!(
                    "(defn kvn8 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[]",
                        &nest2("(kd-r node)", &nest3(KD_LEAF_277, "(if nil 1 nil)"))
                    )
                ),
                disj("kvn8"),
            ),
            (
                format!(
                    "(defn kvn9 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[]",
                        &nest2("(kd-r node)", &nest3(KD_LEAF_277, "(if :else 1 42)"))
                    )
                ),
                disj("kvn9"),
            ),
            // Reports: shapes, heads, arities, and slots.
            (
                format!(
                    "(defn kvr1 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[]",
                        &nest2(
                            "42",
                            &nest3(
                                KD_LEAF_277,
                                &format!("(if :else {} nil)", kd_else_277("kvr1"))
                            )
                        )
                    )
                ),
                disj("kvr1"),
            ),
            (
                format!(
                    "(defn kvr2 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[]",
                        &nest2(
                            "(node)",
                            &nest3(
                                KD_LEAF_277,
                                &format!("(if :else {} nil)", kd_else_277("kvr2"))
                            )
                        )
                    )
                ),
                disj("kvr2"),
            ),
            (
                format!(
                    "(defn kvr3 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[]",
                        &nest2(
                            "(kd-r node 1)",
                            &nest3(
                                KD_LEAF_277,
                                &format!("(if :else {} nil)", kd_else_277("kvr3"))
                            )
                        )
                    )
                ),
                disj("kvr3"),
            ),
            (
                format!(
                    "(defn kvr4 [node qxl qxr qyl qyh xlo xhi ylo yhi] {})",
                    nest(
                        "[]",
                        &nest2(
                            "(kd-r qxl)",
                            &nest3(
                                KD_LEAF_277,
                                &format!("(if :else {} nil)", kd_else_277("kvr4"))
                            )
                        )
                    )
                ),
                disj("kvr4"),
            ),
            // (kvr5 leaf-miss declines like ks1; not repeated.)
            // Self vars: lets, bodies, and first calls.
            (
                kd_defn_277(
                    "kw1",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    "42",
                ),
                disj("kw1"),
            ),
            (
                kd_defn_277(
                    "kw2",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    "(let [s2 (* 2 (:split node))] 1 2)",
                ),
                disj("kw2"),
            ),
            (
                kd_defn_277(
                    "kw3",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    "(let [s2 (* 2 (:split node))] 42)",
                ),
                disj("kw3"),
            ),
            (
                kd_defn_277(
                    "kw4",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    "(let [s2 (* 2 (:split node))] (if (zero? (:axis node)) 42 43))",
                ),
                disj("kw4"),
            ),
            (
                kd_defn_277(
                    "kw6",
                    KD_T1_277,
                    KD_T2_277,
                    "(kd-r node)",
                    "(:leaf node)",
                    KD_LEAF_277,
                    "(let [s2 (* 2 (:split node))] (if (zero? (:axis node)) (vec (concat (node) 43)) 44))",
                ),
                disj("kw6"),
            ),
        ] {
            eval.eval_source(&defn_src).unwrap();
            assert_eq!(
                eval.eval_source(&call_src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{defn_src} / {call_src}"
            );
        }
    }

    #[test]
    fn kd_helpers_decline_277() {
        // Near-miss disjoint/inside helpers decline at runtime
        // resolution (each mutant gets a fresh evaluator).
        let tree = "{:leaf false :axis 0 :split 5 :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}";
        let setup = |eval: &mut crate::Evaluator, disj: &str, ins: &str| {
            eval.eval_source(&format!(
                "(defn kd-dh [lo hi rl rh] {disj}) \
                 (defn kd-ih [lo hi rl rh] {ins}) \
                 (defn kd-r [node] (if (:leaf node) [(:pt node)] (vec (concat (kd-r (:left node)) (kd-r (:right node)))))) \
                 (defn kd-vh [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-dh xlo xhi qxl qxr) (kd-dh ylo yhi qyl qyh)) [] \
                         (and (kd-ih xlo xhi qxl qxr) (kd-ih ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) {leaf} \
                         :else {els}))",
                leaf = KD_LEAF_277,
                els = kd_else_277("kd-vh"),
            ))
            .unwrap();
        };
        let ins = "(and (some? lo) (some? hi) (>= lo rl) (<= hi rh))";
        for (d, i, want) in [
            // A three-arm inside (padded past the call-inline
            // threshold so the visit still fuses).
            (
                "(or (and (some? hi) (< hi rl)) (and (some? lo) (> lo rh)))",
                "(and (some? lo) (>= lo rl) (<= (max (min hi 100) 0) rh))",
                "[[3 7] [8 1]]",
            ),
            // A single-arm disjoint terminal (padded past the
            // call-inline threshold so the visit still fuses).
            (
                "(let [t (and (some? hi) (< hi rl) (> lo -999) (< hi 999) (>= lo lo) (<= hi hi) (= lo lo) (not= hi 999))] (if t t t))",
                ins,
                "[[3 7] [8 1]]",
            ),
            // Wrong slots (prunes or reports per ordinary truth).
            (
                "(or (and (some? lo) (< hi rl)) (and (some? lo) (> lo rh)))",
                ins,
                "[[3 7] [8 1]]",
            ),
            (
                "(or (and (some? hi) (< rl hi)) (and (some? lo) (> lo rh)))",
                ins,
                "[]",
            ),
        ] {
            let mut eval = crate::boot();
            setup(&mut eval, d, i);
            assert_eq!(
                eval.eval_source(&format!("(= (kd-vh {tree} 0 10 0 10 0 10 0 10) {want})"))
                    .unwrap()
                    .last(),
                Some(&Value::Bool(true)),
                "{d} / {i}"
            );
        }
        // A two-body helper declines resolution too (arities and
        // patterns filter in `kd_find_arity` first; the first body
        // is too big to inline away the call shape).
        {
            let helper = "(defn kd-dh [lo hi rl rh] (or (and (some? hi) (< hi rl)) (and (some? lo) (> lo rh))) 2)";
            let mut eval = crate::boot();
            eval.eval_source(&format!(
                "{helper} \
                 (defn kd-ih [lo hi rl rh] {ins}) \
                 (defn kd-r [node] (if (:leaf node) [(:pt node)] (vec (concat (kd-r (:left node)) (kd-r (:right node)))))) \
                 (defn kd-vh [node qxl qxr qyl qyh xlo xhi ylo yhi] \
                   (cond (or (kd-dh xlo xhi qxl qxr) (kd-dh ylo yhi qyl qyh)) [] \
                         (and (kd-ih xlo xhi qxl qxr) (kd-ih ylo yhi qyl qyh)) (kd-r node) \
                         (:leaf node) {leaf} \
                         :else {els}))",
                leaf = KD_LEAF_277,
                els = kd_else_277("kd-vh"),
            ))
            .unwrap();
            assert_eq!(
                eval.eval_source(&format!("(= (kd-vh {tree} 0 10 0 10 0 10 0 10) [])"))
                    .unwrap()
                    .last(),
                Some(&Value::Bool(true)),
                "{helper}"
            );
        }
    }

    #[test]
    fn kd_exotic_fallbacks_277() {
        // Exotic nodes fall back per node (a narrow query forces
        // the split descent; the ordinary replay throws past the
        // missing field).
        let mut eval = crate::boot();
        eval.eval_source(KD_HELPERS_277).unwrap();
        eval.eval_source(&kd_canon_277("kdx")).unwrap();
        for tree in [
            // A pt-less leaf under a split.
            "{:leaf false :axis 0 :split 5 :left {:leaf true} :right {:leaf true :pt [8 1]}}",
            // A split without `:split`, without `:axis`, without a child.
            "{:leaf false :axis 0 :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}",
            "{:leaf false :split 5 :left {:leaf true :pt [3 7]} :right {:leaf true :pt [8 1]}}",
            "{:leaf false :axis 0 :split 5 :right {:leaf true :pt [8 1]}}",
        ] {
            assert!(
                eval.eval_source(&format!("(kdx {tree} 0 4 0 10 0 10 0 10)"))
                    .is_err(),
                "{tree}"
            );
        }
        // An inside report over a `:leaf`-less branch splices the
        // ordinary report; a pt-less leaf reports nil.
        assert_eq!(
            eval.eval_source("(= (kdx {:leaf false :axis 0 :split 5 :left {:leaf true :pt [3 7]} :right {:left {:leaf true :pt [1 2]} :right {:leaf true :pt [3 4]}}} 0 10 0 10 0 10 0 10) [[3 7] [1 2] [3 4]])")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        assert_eq!(
            eval.eval_source("(= (kdx {:leaf true} 0 10 0 10 0 10 0 10) [nil])")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
        // A sorted-map node reports through the ordinary root.
        assert_eq!(
            eval.eval_source(
                "(= (kdx (sorted-map :leaf true :pt [3 7]) 0 10 0 10 0 10 0 10) [[3 7]])"
            )
            .unwrap()
            .last(),
            Some(&Value::Bool(true)),
        );
    }

    #[test]
    fn kd_report_childless_exhausts_depth_277() {
        // A report branch without a child replays an ordinary
        // report that never bottoms out (depth-capped, like the
        // interpreter's own stack guard).
        let mut eval = crate::boot();
        eval.eval_source(KD_HELPERS_277).unwrap();
        eval.eval_source(&kd_canon_277("kdx")).unwrap();
        assert!(
            eval.eval_source(
                "(kdx {:leaf false :right {:leaf true :pt [8 1]}} 0 10 0 10 0 10 0 10)"
            )
            .is_err()
        );
    }

    fn kd_panic_ctx_277(body: super::Exec, root: Value) -> super::KdCtx {
        let kw = |n: &str| Value::Keyword(clj_value::Keyword::new(None, n));
        let arm = |n: &str| super::KdArmRt {
            kid: kw(n),
            updates: super::KdUpdates::new(),
        };
        super::KdCtx {
            q: [0, 10, 0, 10],
            leaf: kw("leaf"),
            pt: kw("pt"),
            split: kw("split"),
            axis: kw("axis"),
            arms: [[arm("left"), arm("right")], [arm("left"), arm("right")]],
            rep: super::KdRepRt {
                leaf: kw("leaf"),
                pt: kw("pt"),
                left: kw("left"),
                right: kw("right"),
                root,
            },
            body: super::KernBody::Exec {
                body: std::sync::Arc::new(body),
                nregs: 9,
            },
        }
    }

    #[test]
    #[should_panic(expected = "kd body vector")]
    fn kd_body_fallback_rejects_non_vectors_277() {
        // The ordinary body always answers a vector (pristine
        // sites); a hostile one trips the invariant.
        let mut eval = crate::boot();
        let ctx = kd_panic_ctx_277(Box::new(|_, _| Ok(Value::Int(1))), Value::Nil);
        let mut out = Vec::new();
        let _ = super::kd_body_fallback(
            &mut eval,
            &ctx,
            &Value::Nil,
            [None, None, None, None],
            &mut out,
        );
    }

    #[test]
    #[should_panic(expected = "kd report vector")]
    fn kd_report_exotic_rejects_non_vectors_277() {
        // The ordinary report always answers a vector; a hostile
        // root trips the invariant.
        let mut eval = crate::boot();
        let root = eval.eval_source("(fn [_] 42)").unwrap().pop().unwrap();
        let ctx = kd_panic_ctx_277(Box::new(|_, _| Ok(Value::Nil)), root);
        let mut out = Vec::new();
        let _ = super::kd_report_exotic(&mut eval, &ctx, &Value::Nil, &mut out);
    }

    #[test]
    fn nq_key_eval_matches_checked_arith() {
        // Every key op evaluates with the ordinary checked
        // errors (`long overflow`, `/ by zero`).
        use super::{QueenKey, QueenOp};
        let col = QueenKey::Col;
        let row = QueenKey::Row;
        assert_eq!(super::queen_key_eval(&col, 7, 3).unwrap(), 3);
        assert_eq!(super::queen_key_eval(&row, 7, 3).unwrap(), 7);
        assert_eq!(super::queen_key_eval(&QueenKey::Lit(-5), 7, 3).unwrap(), -5);
        let arith = |op, a, b| QueenKey::Arith(op, Box::new(a), Box::new(b));
        assert_eq!(
            super::queen_key_eval(&arith(QueenOp::Add, col.clone(), row.clone()), 7, 3).unwrap(),
            10
        );
        assert_eq!(
            super::queen_key_eval(&arith(QueenOp::Sub, col.clone(), row.clone()), 7, 3).unwrap(),
            -4
        );
        assert_eq!(
            super::queen_key_eval(&arith(QueenOp::Mul, col.clone(), row.clone()), 7, 3).unwrap(),
            21
        );
        assert_eq!(
            super::queen_key_eval(&arith(QueenOp::Quot, row.clone(), col.clone()), 7, 3).unwrap(),
            2
        );
        assert_eq!(
            super::queen_key_eval(&arith(QueenOp::Rem, row.clone(), col.clone()), 7, 3).unwrap(),
            1
        );
        assert!(
            super::queen_key_eval(
                &arith(QueenOp::Add, QueenKey::Lit(i64::MAX), QueenKey::Lit(1)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            super::queen_key_eval(
                &arith(QueenOp::Sub, QueenKey::Lit(i64::MIN), QueenKey::Lit(1)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            super::queen_key_eval(
                &arith(QueenOp::Mul, QueenKey::Lit(i64::MAX), QueenKey::Lit(2)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            super::queen_key_eval(
                &arith(QueenOp::Quot, QueenKey::Lit(1), QueenKey::Lit(0)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            super::queen_key_eval(
                &arith(QueenOp::Rem, QueenKey::Lit(1), QueenKey::Lit(0)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            super::queen_key_eval(
                &arith(QueenOp::Quot, QueenKey::Lit(i64::MIN), QueenKey::Lit(-1)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            super::queen_key_eval(
                &arith(QueenOp::Rem, QueenKey::Lit(i64::MIN), QueenKey::Lit(-1)),
                0,
                0
            )
            .is_err()
        );
    }

    #[test]
    fn doseq_print_walks_without_calls() {
        // `(doseq [x coll] (print (str part ...)))` prints row by
        // row with no per-item closure call. (`with-out-str`
        // escapes compilation, so output bytes are covered by the
        // recipe diff; here the return value, edges, and the
        // rebind guard.)
        let mut eval = crate::boot();
        let before = super::DOSEQ_PRINT_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        for src in [
            "(do (defn dq1 [xs] (doseq [x xs] (print (str \"\\n\" x)))) (= (dq1 [1 2]) nil))",
            "(do (defn dq2 [xs] (doseq [x xs] (print x))) (= (dq2 [1 2]) nil))",
            "(do (defn dq3 [xs s] (doseq [x xs] (print (str x s)))) (= (dq3 [1 2] \"!\") nil))",
            "(do (defn dq4 [xs] (doseq [x xs] (print (str x)))) (= (dq4 []) nil))",
            "(do (defn dq5 [n] (doseq [x (range n)] (print (str x \",\")))) (= (dq5 3) nil))",
            "(do (defn dq6 [m] (doseq [x m] (print (str (first x) (second x))))) (= (dq6 {:a 1}) nil))",
            "(do (defn dq7 [xs] (doseq [x xs] (print (str x)))) (def dqlog (atom [])) (with-redefs [print (fn [& xs] (swap! dqlog into xs))] (dq7 [1 2])) (= @dqlog [\"1\" \"2\"]))",
            // A bare item prints as `print` renders it, not as `str`.
            "(do (defn dq8 [xs] (doseq [x xs] (print x))) (= (with-out-str (dq8 [nil [\"a\"] \\c])) \"nil[a]c\"))",
            "(do (defn dq9 [xs s] (doseq [x xs] (print (str x s)))) (= (with-out-str (dq9 [nil [\"a\"]] 1)) \"1[\\\"a\\\"]1\"))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        let after = super::DOSEQ_PRINT_FIRED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "doseq-print shape never fused");
    }

    #[test]
    fn update_arith_fuses_native_adds() {
        // `(update coll k f x)` over native arithmetic applies
        // the op inline; the rest runs the native's own tail.
        let mut eval = crate::boot();
        for src in [
            "(= (update [1 2] 0 + 10) [11 2])",
            "(= (update [1.0] 0 + 2) [3.0])",
            "(= (update [5] 0 - 2) [3])",
            "(= (update [5] 0 * 2) [10])",
            "(= (update [5] 0 / 2) [5/2])",
            "(= (update {:a 1} :a + 10) {:a 11})",
            "(= (update [1] 0 (fn [a b] (+ a b 100)) 10) [111])",
            "(= (update [[]] 0 conj 1) [[1]])",
            "(= (update [1] 0 inc) [2])",
            "(= (try (update [1] 5 + 10) (catch NullPointerException _ :err)) :err)",
            "(= (try (update {:a 1} :b + 10) (catch NullPointerException _ :err)) :err)",
            "(= (try (update [9223372036854775807] 0 + 1) (catch ArithmeticException _ :err)) :err)",
            "(= (with-redefs [update (fn [& _] :v)] (update [1] 0 + 1)) :v)",
            "(= (let [n (atom 0)] (update [(do (swap! n inc) 1)] 0 + (do (swap! n inc) 10)) @n) 2)",
            "(= (loop [j 0 cp [1 2 3 4 5 6]] (if (>= j 5) cp (recur (inc j) (update cp (inc j) + (nth cp j))))) [1 3 6 10 15 21])",
            "(= (let [n (atom [])] (update (do (swap! n conj :m) [1]) (do (swap! n conj :k) 0) + (do (swap! n conj :x) 10)) @n) [:m :k :x])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn tuple_accumulators_stay_in_registers() {
        // A `[a b]` accumulator whose tails build the next tuple keeps
        // it in registers; every other tail, `reduced`, an empty coll
        // and a non-vector init answer exactly like the plain reduce.
        let mut eval = crate::boot();
        eval.eval_source(
            "(defn t1 [xs] (reduce (fn [[a b] x] [(+ a x) (* b x)]) [0 1] xs))
             (defn t2 [xs] (reduce (fn [[a b] x] (if (odd? x) [(+ a x) b] (vector a (+ b x)))) [0 0] xs))
             (defn t3 [xs] (reduce (fn [[a b] x] (if (> x 2) (reduced [a b :stop]) [(+ a x) b])) [0 0] xs))
             (defn t4 [init xs] (reduce (fn [[a b] x] [b a]) init xs))
             (defn t5 [xs] (reduce (fn [[a b] x] [a b x]) [0 0] xs))
             (defn t6 [xs] (reduce (fn [[lo hi] x]
                                     (let [y (* 2 x)]
                                       (case (mod x 3) 0 [lo hi] 1 [(min lo y) hi] [lo (max hi y)])))
                                   [100 -100] xs))
             (defn t7 [xs] (reduce (fn [[a b] x] [(conj (or a []) x) b]) nil xs))
             (defn t8 [xs] (reduce (fn [[a b] x] (if (= x 3) {:done a} [(+ a x) b])) [0 0] xs))
             (defn t9 [xs] (reduce (fn [[a b] x] (if (= x 2) (list (+ a x) b) [(+ a x) b])) [0 0] xs))
             (defn t10 [xs] (reduce (fn [[q d] w] [(conj q w) (assoc d w 1)]) [[] (vec (repeat 4 0))] xs))
             (defn t11 [xs] (reduce (fn [[a b] x] [(/ a x) b]) [1 1] xs))
             (defn t12 [xs] (reduce (fn [[a] x] (cond (neg? x) [a] :else [(+ a x)])) [0] xs))
             (defn t13 [xs] (reduce (fn [[a b] x] ^:m [b a]) [1 2] xs))
             (defn t14 [xs] (reduce (fn [[a b] x] (do (identity x) [b a])) [1 2] xs))
             (defn t15 [xs] (reduce (fn [[a :as all] x] [(+ a x) (count all)]) [0] xs))
             (defn t16 [xs] (reduce (fn [[a & r] x] [(+ a x)]) [0] xs))
             (defn t17 [xs] (reduce (fn [[a b] x] [(+ a x) b]) [0 :b] (eduction (map inc) xs)))
             (defn t18 [i xs] (reduce (fn [[a b] x] [(+ a x) b]) [i (* 2 i)] xs))
             (defn t19 [init xs] (reduce (fn [[a b] x] [(+ a x) b]) init (eduction (map inc) xs)))
             (defn t20 [xs] (reduce (fn [[a b] x]) [1 2] xs))
             (defn t21 [xs] (reduce (fn [[a b] x] (if (odd? x) [b a] (let [y x]))) [1 2] xs))",
        )
        .unwrap();
        for (src, want) in [
            ("(t1 [1 2 3])", "[6 6]"),
            ("(t1 [])", "[0 1]"),
            ("(t2 (range 5))", "[4 6]"),
            ("(t3 [1 2 3 4])", "[3 0 :stop]"),
            ("(let [i [1 2]] (identical? i (t4 i [])))", "true"),
            ("(t4 [1 2] [:x :y :z])", "[2 1]"),
            ("(t4 '(1 2) [:x])", "[2 1]"),
            ("(t5 [1 2])", "[0 0 2]"),
            ("(t6 (range 10))", "[2 16]"),
            ("(t7 [1 2])", "[[1 2] nil]"),
            ("(t8 [1 2 3])", "{:done 3}"),
            ("(t9 [1 2 3])", "[6 0]"),
            ("(t10 [0 2])", "[[0 2] [1 0 1 0]]"),
            (
                "(try (t11 [1 0]) (catch ArithmeticException _ :div0))",
                ":div0",
            ),
            ("(t12 [1 -5 2])", "[3]"),
            ("[(t13 [0]) (meta (t13 [0]))]", "[[2 1] {:m true}]"),
            ("(t14 [0 0 0])", "[2 1]"),
            ("(t15 [1 2])", "[3 2]"),
            ("(t16 [1 2])", "[3]"),
            ("(t17 [1 2])", "[5 :b]"),
            ("(t18 1 [])", "[1 2]"),
            ("(t18 1 [5 6])", "[12 2]"),
            ("(t19 [0 :b] [1 2])", "[5 :b]"),
            ("[(t20 []) (t20 [1])]", "[[1 2] nil]"),
            ("[(t21 [1]) (t21 [2 1])]", "[[2 1] [nil nil]]"),
            ("(with-redefs [reduce (fn [& _] :v)] (t1 [1 2]))", ":v"),
            (
                "[(apply peek [(conj clojure.lang.PersistentQueue/EMPTY 4 5)]) (apply range [1 4])]",
                "[4 (1 2 3)]",
            ),
        ] {
            let check = format!("(= {src} (quote {want}))");
            assert_eq!(
                eval.eval_source(&check).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn update_in_arith_walks_literal_paths() {
        // `(update-in coll [k ...] f [x])` over a literal path steps
        // each level in place and applies native arithmetic inline;
        // everything else answers exactly like the native.
        let mut eval = crate::boot();
        for src in [
            "(= (update-in {:a [[0 0] [0 0]]} [:a 1 0] + 5) {:a [[0 0] [5 0]]})",
            "(= (update-in {:a [1 2]} [:a 0] inc) {:a [2 2]})",
            "(= (update-in {:d [1.0]} [:d 0] + 0.5) {:d [1.5]})",
            "(= (update-in {:a {:b [1]}} [:a :b] conj 2) {:a {:b [1 2]}})",
            "(= (update-in {:a 1} [:a] (fn [x] (* x 10))) {:a 10})",
            "(= (update-in {} [:a :b] (fnil + 0) 3) {:a {:b 3}})",
            "(= (try (update-in {:a {}} [:a :b] + 1) (catch NullPointerException _ :err)) :err)",
            "(= (try (update-in [[9223372036854775807]] [0 0] + 1) (catch ArithmeticException _ :err)) :err)",
            "(= (with-redefs [update-in (fn [& _] :v)] (update-in {} [:a] inc)) :v)",
            "(= (let [n (atom [])] (update-in (do (swap! n conj :m) {:a 1}) [(do (swap! n conj :k) :a)] + (do (swap! n conj :x) 10)) @n) [:m :k :x])",
            "(= (reduce (fn [m j] (update-in m [:a (mod j 2)] + j)) {:a [0 0]} (range 5)) {:a [6 4]})",
            "(= (update-in {:a {:b {:c {:d {:e 1}}}}} [:a :b :c :d :e] inc) {:a {:b {:c {:d {:e 2}}}}})",
            "(= (update-in {:a 1} [:a] + 1 2) {:a 4})",
            "(= (let [p [:a]] (update-in {:a 1} p inc)) {:a 2})",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn mapv_multi_walks_vectors_and_ranges_in_lockstep() {
        // `(mapv f c1 c2 ...)` over vectors and ranges indexes
        // them to the shortest; the rest runs the ordinary call
        // on the evaluated values.
        let mut eval = crate::boot();
        for src in [
            "(= (mapv (fn [a b] (+ a b)) [1 2] [10 20]) [11 22])",
            "(= (mapv (fn [a i] (+ a i)) [10 20] (range 2)) [10 21])",
            "(= (mapv (fn [j g1 g2] (+ j g1 g2)) (range 2) [10 20] [100 200]) [110 221])",
            "(= (mapv (fn [a b] [a b]) [1 2 3] [10]) [[1 10]])",
            "(= (mapv (fn [a b] [a b]) [] [1]) [])",
            "(= (mapv (fn [a b] [a b]) [1] (range 0)) [])",
            "(= (mapv (fn [[a b] c] (+ a b c)) [[1 2] [3 4]] [10 20]) [13 27])",
            "(= (let [k 100] (mapv (fn [a b] (+ a b k)) [1] [2])) [103])",
            "(= (mapv (fn [a b] (+ a b)) [1 2] (map inc [10 20])) [12 23])",
            "(= (mapv + [1] [2]) [3])",
            "(= (mapv (fn [a b c d] (+ a b c d)) [1] [2] [3] [4]) [10])",
            "(= (mapv (fn [a] a) [1]) [1])",
            "(= (try (mapv (fn [a] a) [1] [2]) (catch clojure.lang.ArityException _ :err)) :err)",
            "(= (mapv (fn [a & r] [a r]) [1] [2]) [(vector 1 (list 2))])",
            "(= (mapv (fn nm [a b] (+ a b)) [1] [2]) [3])",
            "(= (mapv (fn [a b] ((fn [x] x) a)) [1] [2]) [1])",
            "(= (with-redefs [mapv (fn [& _] :v)] (mapv (fn [a b] a) [1] [2])) :v)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn for_count_fuses_two_level_comprehensions() {
        // `(count (for [i r1 j r2] ...))` walks both levels
        // directly; anything else counts normally.
        let mut eval = crate::boot();
        for src in [
            "(= (count (for [i (range 3) j (range 3)] [i j])) 9)",
            "(= (count (for [i (range 3) j (range (inc i) 3)] 1)) 3)",
            "(= (count (for [i [1 2] j [10 20]] (+ i j))) 4)",
            "(= (count (for [i (range 3) j (range 3) :when (> j i)] 1)) 3)",
            "(= (count (for [i (range 3) j (range 3) :when (> j 10)] 1)) 0)",
            "(= (let [k 1] (count (for [i (range 2) j (range 2) :when (= (+ i j) k)] 1))) 2)",
            "(= (count (for [[a b] [[1 2] [3 4]] j (range a)] 1)) 4)",
            "(= (count (for [i [] j (range 3)] 1)) 0)",
            "(= (count (for [i (range 3) j []] 1)) 0)",
            "(= (count (for [i (range 2) j (map inc [10 20])] 1)) 4)",
            "(= (count (for [i (map inc [1 2]) j (range 2)] 1)) 4)",
            "(= (count [1 2 3]) 3)",
            "(= (count (map inc [1 2])) 2)",
            "(= (count (mapcat (fn [i] [i]) [1 2])) 2)",
            "(= (count (mapcat list [1 2])) 2)",
            "(= (count (mapcat (fn nm [i] [i]) [1])) 1)",
            "(= (count (mapcat (fn [& xs] xs) [1])) 1)",
            "(= (count (mapcat (fn ([i] [i]) ([i j] [i j])) [1])) 1)",
            "(= (count (mapcat (fn [i] i [i]) [1 2])) 2)",
            "(= (count (mapcat (fn [i] (filter pos? [i])) [1 -2])) 1)",
            "(= (count (mapcat (fn [i] (map vector [i] [i])) [1])) 1)",
            "(= (try (count (mapcat (fn [i] (map (fn [a b] a) [i])) [1 2])) (catch clojure.lang.ArityException _ :err)) :err)",
            "(= (count (mapcat (fn [i] (map (fn nm [j] j) [i])) [1])) 1)",
            "(= (count (mapcat (fn [i] (map (fn [j] ((fn [x] x) j)) [i])) [1 2])) 2)",
            "(= (count (for [i (range 2) j (range 2) k (range 2)] 1)) 8)",
            "(= (with-redefs [count (fn [& _] :v)] (count (for [i [1] j [2]] 1))) :v)",
            "(= (try (with-redefs [mapcat (fn [& _] :v)] (count (for [i [1] j [2]] 1))) (catch UnsupportedOperationException _ :err)) :err)",
            "(= (try (count (mapcat (fn [a b] a) [1])) (catch clojure.lang.ArityException _ :err)) :err)",
            "(= (try (count (mapcat (fn [i] (map (fn [a b] a) [i])) [1])) (catch clojure.lang.ArityException _ :err)) :err)",
            "(= (count (for [i [1 2] [a b] [[10 20] [30 40]]] 1)) 4)",
            "(= (count (for [[a b] [[1 2] [3 4]] j [10 20]] 1)) 4)",
            "(= (count (for [i [1 2] j (map inc [10 20]) :when (even? j)] 1)) 0)",
            "(= (count (for [i (map vector [1 2] [3 4]) j [10]] 1)) 2)",
            "(= (count (for [i (concat [1 2] [3]) j [10]] 1)) 3)",
            "(= (count (mapcat (fn [i] (__for-keep* (fn [j] j) [i] i)) [1 2])) 2)",
            "(= (count (mapcat (fn [i] (__for-keep* (fn [j] (loop [k 0] (if (= k j) k (recur (inc k))))) [i] clojure.core/__for-keep*)) [1 2])) 2)",
            "(= (try (count (mapcat vector)) (catch UnsupportedOperationException _ :err)) :err)",
            "(= (try (count (mapcat (fn [i] (__for-keep* (fn [j] j) [i])) [1 2])) (catch clojure.lang.ArityException _ :err)) :err)",
            "(= (try (count (mapcat (fn [i] (__for-keep* (fn [j k] j) [i] clojure.core/__for-keep*)) [1 2])) (catch clojure.lang.ArityException _ :err)) :err)",
            "(= (count (mapcat (fn [i] (map (fn [[a b]] a) [[i]])) [1 2])) 2)",
            "(= (count (mapcat (fn [[a b]] (map (fn [j] j) [a])) [[1 2] [3 4]])) 2)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn for_reduce_fuses_two_level_comprehensions() {
        // `(reduce f init (for [i r1 j r2] ...))` walks both
        // levels directly, combining per item; anything else
        // reduces the evaluated comprehension normally.
        let mut eval = crate::boot();
        for src in [
            "(= (reduce + 0 (for [i (range 3) j (range 3)] (+ i j))) 18)",
            "(= (reduce + (for [i (range 3) j (range 3)] (+ i j))) 18)",
            "(= (reduce + (for [i [] j [1]] 1)) 0)",
            "(= (reduce + (for [i [1] j [1]] \"a\")) \"a\")",
            "(= (reduce (fn [a x] (+ a x)) 0 (for [i (range 2) j (range (inc i) 2)] 1)) 1)",
            "(= (reduce conj [] (for [i (range 2) j (range 2)] [i j])) [[0 0] [0 1] [1 0] [1 1]])",
            "(= (let [k 10] (reduce + 0 (for [i (range 2) j (range 2) :when (= (+ i j) k)] 1))) 0)",
            "(= (reduce + 0 (for [i (range 2) j (map inc [1 2])] j)) 10)",
            "(= (reduce + 0 (for [i (map inc [1 2]) j (range 2)] 1)) 4)",
            "(= (reduce (fn [a x] (if (> a 3) (reduced :done) (+ a x))) 0 (for [i (range 5) j (range 5)] 1)) :done)",
            "(= (reduce (fn [a x] (if (> a 3) (reduced :done) (+ a x))) 0 (for [i [1] j (map inc [1 2 3 4 5])] 1)) :done)",
            "(= (reduce + 0 (for [i (range 2) j (range 2) :when (even? (+ i j))] 1)) 2)",
            "(= (reduce + 0 (for [i (range 2) j (map inc [1 2]) :when (even? j)] j)) 4)",
            "(= (let [op +] (reduce op 0 (for [i (range 2) j (range 2)] 1))) 4)",
            "(= (try (reduce 5 0 (for [i (range 2) j (range 2)] 1)) (catch ClassCastException _ :err)) :err)",
            "(= (try (reduce 5 0 (for [i (range 2) j (map inc [1])] 1)) (catch ClassCastException _ :err)) :err)",
            "(= (reduce + 0 [1 2]) 3)",
            "(= (reduce + 0 (map inc [1 2])) 5)",
            "(= (try (reduce +) (catch clojure.lang.ArityException _ :err)) :err)",
            "(= (with-redefs [reduce (fn [& _] :v)] (reduce + 0 (for [i [1] j [2]] 1))) :v)",
            "(= (with-redefs [mapcat (fn [& _] [5])] (reduce + 0 (for [i [1] j [2]] 1))) 5)",
            "(= (reduce + 0 (for [i [1 2] [a b] [[10 20] [30 40]]] 1)) 4)",
            "(= (reduce + 0 (for [[a b] [[1 2] [3 4]] j [10 20]] 1)) 4)",
            "(= (reduce + 0 (mapcat (fn [i] (map (fn [[a b]] a) [[i]])) [1 2])) 3)",
            "(= (reduce + 0 (mapcat (fn [[a b]] (map (fn [j] j) [a])) [[1 2] [3 4]])) 4)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn static_abs_runs_ints_and_doubles_inline() {
        // `(Math/abs x)` answers ints and doubles without the
        // static dispatch; anything else re-resolves.
        let mut eval = crate::boot();
        for src in [
            "(= (Math/abs -5) 5)",
            "(= (Math/abs 5) 5)",
            "(= (Math/abs -5.5) 5.5)",
            "(= (Math/abs -9223372036854775808) -9223372036854775808)",
            "(= (Math/abs -0.0) 0.0)",
            "(= (Math/abs 5N) 5.0)",
            "(= (try (Math/abs \"a\") (catch ClassCastException _ :err)) :err)",
            "(= (with-redefs [clojure.core/__static* (fn [& _] :v)] (Math/abs -5)) :v)",
            "(= (Math/pow 2.0 3.0) 8.0)",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn static_abs_shape_leaves_computed_names_to_general_invocation() {
        use super::{Expr, Var};

        let head = Expr::Global(Var {
            id: 0,
            sym: clj_value::Symbol::new(Some("clojure.core"), "__static*"),
        });
        let abs = clj_value::Value::Str("abs".into());
        // Computed names (not string consts) never match.
        assert!(
            super::static_abs_shape(
                &head,
                &[Expr::Local(0), Expr::Quote(abs.clone()), Expr::Local(1)]
            )
            .is_none()
        );
        assert!(
            super::static_abs_shape(
                &head,
                &[Expr::Quote(abs.clone()), Expr::Local(0), Expr::Local(1)]
            )
            .is_none()
        );
        // Other classes, members, and arities never match.
        let math = clj_value::Value::Str("java.lang.Math".into());
        assert!(
            super::static_abs_shape(
                &head,
                &[
                    Expr::Quote(math.clone()),
                    Expr::Quote(abs.clone()),
                    Expr::Local(0),
                    Expr::Local(1)
                ]
            )
            .is_none()
        );
        let max = clj_value::Value::Str("max".into());
        assert!(
            super::static_abs_shape(
                &head,
                &[
                    Expr::Quote(math.clone()),
                    Expr::Quote(max.clone()),
                    Expr::Local(0)
                ]
            )
            .is_none()
        );
        let long = clj_value::Value::Str("java.lang.Long".into());
        assert!(
            super::static_abs_shape(
                &head,
                &[
                    Expr::Quote(long.clone()),
                    Expr::Quote(abs.clone()),
                    Expr::Local(0)
                ]
            )
            .is_none()
        );
    }

    #[test]
    fn mapv_inlineable_walks_exotic_forms() {
        use super::{Expr, Var};

        let local = Expr::Local(0);
        let var = Var {
            id: 0,
            sym: clj_value::Symbol::new(None, "x"),
        };
        let sym = clj_value::Symbol::new(None, "s");
        assert!(
            super::mapv_inlineable_strict(&[
                Expr::Set {
                    var: var.clone(),
                    val: Box::new(local.clone()),
                },
                Expr::WithBindings {
                    map: Box::new(local.clone()),
                    body: vec![local.clone()],
                },
                Expr::Assert {
                    test: Box::new(local.clone()),
                    message: Some(Box::new(local.clone())),
                    form: String::new(),
                },
                Expr::Assert {
                    test: Box::new(local.clone()),
                    message: None,
                    form: String::new(),
                },
                Expr::Time {
                    expr: Box::new(local.clone()),
                },
                Expr::WithOutStr {
                    out: sym.clone(),
                    body: vec![local.clone()],
                },
                Expr::WithInStr {
                    input: sym.clone(),
                    s: Box::new(local.clone()),
                    body: vec![local.clone()],
                },
                Expr::LazySeqStar {
                    body: std::sync::Arc::new(vec![local.clone()]),
                },
                Expr::DelayStar {
                    display: String::new(),
                    body: vec![local.clone()],
                },
                Expr::Locking {
                    lockee: Box::new(local.clone()),
                    body: vec![local.clone()],
                },
                Expr::Sync {
                    body: vec![local.clone()],
                },
                Expr::Io {
                    body: vec![local.clone()],
                },
            ])
            .0
        );
        assert!(!super::mapv_inlineable_strict(&[Expr::Recur(vec![local])]).0);
    }

    #[test]
    fn mapv_shapes_decline_near_misses() {
        // Near-miss mapvs decline every shape arm; exotic bodies
        // (throw, redefs, case) inline with the same values.
        let mut eval = crate::boot();
        for src in [
            // map_str: multi-form body.
            "(= (mapv (fn [[k v]] (str k) (str v)) {:a 1}) [\"1\"])",
            // map_str: body is a local.
            "(= (mapv (fn [[k v]] k) {:a 1}) [:a])",
            // map_str: empty str.
            "(= (mapv (fn [[k v]] (str)) {:a 1}) [\"\"])",
            // multi: multi-arity fn.
            "(= (mapv (fn ([x] x) ([x y] [x y])) [1] [2]) [[1 2]])",
            // multi: nested loop declines inlining.
            "(= (mapv (fn [x y] ((fn [z] (loop [i 0] (if (= i z) i (recur (inc i))))) x)) [1 2] [3 4]) [1 2])",
            // inline: multi-arity fn.
            "(= (mapv (fn ([x] x) ([x y] [x y])) [1 2]) [1 2])",
            // inline: body with its own loop.
            "(= (mapv (fn [x] (loop [i 0] (if (= i x) i (recur (inc i))))) [1 2]) [1 2])",
            // inline: global call stays tiered.
            "(= (do (defn mfoo ([x] x) ([x y] [x y])) (mapv (fn [x] (mfoo x)) [1 2])) [1 2])",
            // inline: static parse defers to its native.
            "(= (mapv (fn [x] (Long/parseLong x)) [\"1\" \"2\"]) [1 2])",
            "(= (mapv (fn [x] (java.lang.Long/parseLong x)) [\"1\" \"2\"]) [1 2])",
            "(= (mapv (fn [x] (java.lang.Integer/parseInt x)) [\"3\"]) [3])",
            "(= (mapv (fn [x] (java.lang.Double/parseDouble x)) [\"1.5\"]) [1.5])",
            // inline: redefs inside the body.
            "(= (mapv (fn [x] (with-redefs [+ -] (+ x 1))) [1 2]) [0 1])",
            // inline: case inside the body.
            "(= (mapv (fn [x] (case x 1 :one :other)) [1 2]) [:one :other])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
        // Arity errors surface like the source call.
        for src in [
            "(mapv (fn [x y] [x y]) [1])",
            "(mapv (fn [x] (throw (ex-info \"e\" {}))) [1])",
        ] {
            assert!(eval.eval_source(src).is_err(), "{src}");
        }
        // Rebound sites run the ordinary call.
        eval.eval_source("(def strop str)").unwrap();
        eval.eval_source("(defn mms [m] (mapv (fn [[k v]] (str k v)) m))")
            .unwrap();
        assert_eq!(
            eval.eval_source(
                "(= (with-redefs [str (fn [& xs] (apply strop xs))] (mms {:a 1})) [\":a1\"])"
            )
            .unwrap()
            .last(),
            Some(&Value::Bool(true)),
        );
        eval.eval_source("(defn mmv [a b] (mapv (fn [x y] (+ x y)) a b))")
            .unwrap();
        assert_eq!(
            eval.eval_source("(= (with-redefs [mapv (fn [f & cs] :rb)] (mmv [1] [2])) :rb)")
                .unwrap()
                .last(),
            Some(&Value::Bool(true)),
        );
    }

    #[test]
    #[should_panic(expected = "mapv groups cover every form")]
    fn mapv_inl_call_rejects_non_call_forms() {
        let _ = super::mapv_inl_call(&super::Expr::Local(0), false);
    }

    #[test]
    fn cond_dispatch_falls_back_to_shared_generic_when_eq_rebound() {
        // A string dispatch fuses; rebinding `=` invalidates the
        // fused site, so the shared generic chain runs instead and
        // observes the rebound `=` on both its branches.
        let mut eval = crate::boot();
        let defn = "
            (defn pick [op]
              (cond
                (= op \"aa\") :first
                (= op \"bb\") :second
                :else :other))";
        eval.eval_source(defn).unwrap();
        for src in [
            "(= [(pick \"aa\") (pick \"bb\") (pick \"zz\")] [:first :second :other])",
            "(= (with-redefs [= (fn [& _] true)] [(pick \"aa\") (pick \"zz\")]) [:first :first])",
            "(= (with-redefs [= (fn [& _] false)] [(pick \"aa\") (pick \"bb\")]) [:other :other])",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn hot_scalar_calls_preserve_checked_inputs_and_redefinition() {
        let mut eval = crate::boot();
        let src = "
            (defn score [xs i factor]
              (let [x (nth xs i) y (nth xs (inc i)) z (* x factor)]
                (if (< x y) (+ z (* y y) (inc i)) (- z y))))
            (dotimes [_ 128] (let [f score] (f [1 2 6] 0 2)))
            score";
        let forms = eval.eval_source(src).unwrap();
        let (code, arity) = super::fixed_target(forms.last().unwrap(), 3).expect("fixed closure");
        let mut args = [
            Value::Vector(clj_value::Vector::from_ints(vec![1, 2, 6])),
            Value::Int(0),
            Value::Int(2),
        ];
        assert_eq!(
            super::scalar_call(&mut eval, code, arity, &mut args),
            Some(Value::Int(7))
        );
        args[1] = Value::Bool(false);
        assert_eq!(super::scalar_call(&mut eval, code, arity, &mut args), None);
        for src in [
            "(= 7 (score (subvec [0 1 2 6] 1) 0 2))",
            "(= 3 (with-redefs [nth (fn [_ _] 3)] (score [1 2 6] 0 2)))",
            "(try (score [1 2 6] 7 2) (catch IndexOutOfBoundsException _ true))",
        ] {
            assert_eq!(
                eval.eval_source(src).unwrap().last(),
                Some(&Value::Bool(true)),
                "{src}"
            );
        }
    }

    #[test]
    fn compiled_closures_debug_their_display() {
        // `Closure`'s derived `Debug` reaches the compiled fn, which
        // shows its display name only (its code is closures).
        let mut eval = crate::boot();
        let v = eval.eval_source("(fn named-for-debug [x] x)").unwrap();
        assert!(matches!(v.last(), Some(Value::Extension(_))));
        let shown = format!("{:?}", v.last());
        assert!(shown.contains("CompiledFun"), "{shown}");
        assert!(shown.contains("named-for-debug"), "{shown}");
        assert!(shown.contains("rec: Some(1)"), "{shown}");
    }

    #[test]
    fn prepared_inc_dec_run_inline_and_overflow_through_the_native() {
        // `mapv` prepares its fn once: a genuine `inc`/`dec` on a long
        // steps inline, while overflow and other numbers take the native.
        let mut eval = crate::boot();
        for src in [
            "(= (mapv inc [1 2]) [2 3])",
            "(= (mapv dec [1 2]) [0 1])",
            "(= (mapv dec [1.5 3N]) [0.5 2N])",
        ] {
            let v = eval.eval_source(src).unwrap();
            assert_eq!(v.last(), Some(&Value::Bool(true)), "{src}");
        }
        let overflow = eval.eval_source("(mapv dec [-9223372036854775808])");
        assert!(overflow.is_err());
    }

    #[test]
    fn patch_jump_ignores_non_jump_step() {
        let mut steps = [super::Step::Recur(Box::default())];
        super::patch_jump(&mut steps, 0);
    }

    #[test]
    fn and_or_test_recognizes_and_or_and_rejects_live_reads() {
        use crate::expr::{Expr, Pattern};
        let sym = || Pattern::Symbol("g".to_owned());
        let g0 = || Expr::Local(0);
        let a = Expr::Literal(Value::Bool(true));
        let b_pure = Expr::Literal(Value::Int(7));
        let b_reads = Expr::Local(0);

        let and_pure = Expr::Let {
            bindings: vec![(sym(), a.clone())],
            body: vec![Expr::If {
                test: Box::new(g0()),
                then: Box::new(b_pure.clone()),
                els: Box::new(g0()),
            }],
        };
        assert!(matches!(
            super::and_or_test(&and_pure, 0),
            Some((_, _, true))
        ));

        let or_pure = Expr::Let {
            bindings: vec![(sym(), a.clone())],
            body: vec![Expr::If {
                test: Box::new(g0()),
                then: Box::new(g0()),
                els: Box::new(b_pure),
            }],
        };
        assert!(matches!(
            super::and_or_test(&or_pure, 0),
            Some((_, _, false))
        ));

        let reads_g = Expr::Let {
            bindings: vec![(sym(), a)],
            body: vec![Expr::If {
                test: Box::new(g0()),
                then: Box::new(b_reads),
                els: Box::new(g0()),
            }],
        };
        assert!(super::and_or_test(&reads_g, 0).is_none());
        assert!(super::and_or_test(&super::Expr::Literal(Value::Nil), 0).is_none());
    }
    /// Define `defs`, then check each `(form, printed)` row in the
    /// same evaluator: `printed` is the form's `pr-str`. Bodies sit
    /// in `defn`s so the VM (not the top-level tree walk) compiles
    /// them.
    fn rows_277(defs: &str, rows: &[(&str, &str)]) {
        let mut eval = crate::boot();
        eval.eval_source(defs).unwrap();
        for (src, want) in rows {
            let got = eval.eval_source(&format!("(pr-str {src})")).unwrap();
            assert_eq!(got.last(), Some(&Value::Str((*want).into())), "{src}");
        }
    }

    #[test]
    fn count_eq_counts_hoisted_values_277() {
        // Char `E`s count directly (closed locals and pure core
        // calls hoist), other `E`s run the count-filter road over
        // the same items, maps walk entries, and a rebound site or
        // an unwalkable coll behaves like the ordinary call.
        rows_277(
            "(binding [*warn-on-reflection* *warn-on-reflection*] (require 'clojure.string))
             (defn ce1 [s ch] (count (filter (fn [x] (= x ch)) s)))
             (defn ce2 [s] (count (filter (fn [x] (= (char 97) x)) s)))
             (defn ce3 [s] (count (filter (fn [x] (= x (first s))) s)))
             (defn ce4 [s] (count (filter (fn [x] (= x (clojure.string/trim s))) s)))
             (defn ce5 [m] (count (filter (fn [[k v]] (= v \\a)) m)))
             (defn ce6 [m] (count (filter (fn [[k v]] (= v 1)) m)))
             (defn ce7 [c] (count (filter (fn [x] (= x 1)) c)))
             (defn ce8 [c] (count (filter (fn [x] 1 (= x 2)) c)))
             (defn ce9 [c] (count (filter (fn [x] (= x 2 2)) c)))",
            &[
                ("(ce1 \"banana\" \\a)", "3"),
                ("(ce1 \"\" \\a)", "0"),
                ("(ce1 [\\a 1 \\a] \\a)", "2"),
                ("(ce2 \"abca\")", "2"),
                ("(ce3 \"abca\")", "2"),
                ("(ce4 \" a \")", "0"),
                ("(ce5 {:x \\a :y \\b :z \\a})", "2"),
                ("(ce6 {:x 1 :y 2 :z 1})", "2"),
                ("(ce7 [1 2 1])", "2"),
                ("(ce8 [2 3 2])", "2"),
                ("(ce9 [2 3 2])", "2"),
                ("(try (ce1 5 \\a) (catch Throwable _ :threw))", ":threw"),
                (
                    "(with-redefs [filter (fn [p c] [1 2 3])] (ce1 \"aaa\" \\a))",
                    "3",
                ),
            ],
        );
    }

    #[test]
    fn count_filter_walks_and_declines_277() {
        // Destructured and map walks count inline; multi-arity,
        // rest, two-param, and nested-fn predicates decline to the
        // ordinary call; a rebound site or an unwalkable coll
        // behaves like the ordinary call.
        rows_277(
            "(defn cf1 [c] (count (filter (fn [[a b]] (> a b)) c)))
             (defn cf2 [m] (count (filter (fn [[k v]] (odd? v)) m)))
             (defn cf3 [c] (count (filter (fn ([x] x) ([x y] x)) c)))
             (defn cf4 [c] (count (filter (fn [x & r] x) c)))
             (defn cf5 [c] (count (filter (fn [x y] x) c)))
             (defn cf6 [c] (count (filter (fn [x] (fn? (fn [] x))) c)))",
            &[
                ("(cf1 [[2 1] [1 2] [3 0]])", "2"),
                ("(cf2 {:a 1 :b 2 :c 3})", "2"),
                ("(cf3 [1 nil 2])", "2"),
                ("(cf4 [1 nil])", "1"),
                ("(cf5 [])", "0"),
                ("(cf6 [1 nil])", "2"),
                ("(try (cf1 5) (catch Throwable _ :threw))", ":threw"),
                (
                    "(with-redefs [filter (fn [p c] [1])] (cf1 [[2 1] [3 1]]))",
                    "1",
                ),
            ],
        );
    }

    #[test]
    fn every_inline_declines_non_unary_literals_277() {
        // Multi-arity, rest, and two-param predicates decline to
        // the ordinary `every?`.
        rows_277(
            "(defn ev1 [c] (every? (fn ([x] x) ([x y] y)) c))
             (defn ev2 [c] (every? (fn [x & r] x) c))
             (defn ev3 [c] (every? (fn [x y] x) c))",
            &[
                ("(ev1 [1 2])", "true"),
                ("(ev2 [1 nil])", "false"),
                ("(ev3 [])", "true"),
            ],
        );
    }

    #[test]
    fn doseq_print_declines_and_edges_277() {
        // Near-miss print loops decline; an empty `str` prints
        // nothing; a throwing seq propagates from the walk.
        rows_277(
            "(defn dp1 [c] (doseq [x c] (print (str))))
             (defn dp2 [c] (doseq [x c] (print x)))
             (defn dp3 [s] (dorun s))
             (defn dp4 [] (dorun (map (fn [a b] (print a)) [])))
             (defn dp5 [] (dorun (map (fn [[a]] (print a)) [])))
             (defn dp6 [] (dorun (map (fn [a] (print a) (print a)) [])))
             (defn dp7 [c] (doseq [x c] (print (inc x))))
             (defn dp8 [c y] (doseq [x c] (print y)))",
            &[
                ("(with-out-str (dp1 [1 2]))", "\"\""),
                ("(with-out-str (dp1 (map inc [1 2])))", "\"\""),
                (
                    "(try (dp2 (map (fn [y] (/ 1 y)) [0])) (catch Throwable _ :threw))",
                    ":threw",
                ),
                ("(dp3 (map inc [1]))", "nil"),
                ("(dp4)", "nil"),
                ("(dp5)", "nil"),
                ("(dp6)", "nil"),
                ("(with-out-str (dp7 [1 2]))", "\"23\""),
                ("(with-out-str (dp8 [1 2] 7))", "\"77\""),
            ],
        );
    }

    #[test]
    fn fused_sites_fall_back_when_rebound_277() {
        // Each fused road re-checks its core sites per call: a
        // rebound op runs the ordinary call (which sees the
        // rebinding).
        rows_277(
            "(defn fc1 [n] (count (for [i (range n) j (range n)] [i j])))
             (defn fc2 [n] (count (for [i (range n) j (map (fn [y] (/ 1 y)) [0])] [i j])))
             (defn fr1 [n] (reduce + 0 (for [i (range n) j (range n)] (* i j))))
             (defn ua [m] (update m :a + 1))
             (defn uia [m] (update-in m [:a :b] + 1))
             (defn smk [m x] (some (fn [[k v]] (when (= (:id v) x) k)) m))
             (defn rfm [c] (reduce + 0 (map (fn [x] (* x x)) c)))
             (defn ab1 [x] (Math/abs x))",
            &[
                ("(fc1 2)", "4"),
                ("(try (fc2 2) (catch Throwable _ :threw))", ":threw"),
                ("(with-redefs [count (fn [_] :c)] (fc1 2))", ":c"),
                ("(fr1 3)", "9"),
                ("(with-redefs [reduce (fn [& _] :r)] (fr1 2))", ":r"),
                ("(ua {:a 1})", "{:a 2}"),
                ("(with-redefs [update (fn [& _] :u)] (ua {:a 1}))", ":u"),
                ("(uia {:a {:b 1}})", "{:a {:b 2}}"),
                ("(with-redefs [update-in (fn [& _] :u)] (uia {}))", ":u"),
                ("(smk {:a {:id 1} :b {:id 2}} 2)", ":b"),
                (
                    "(with-redefs [some (fn [& _] :s)] (smk {:a {:id 1}} 1))",
                    ":s",
                ),
                ("(rfm [1 2])", "5"),
                ("(with-redefs [map (fn [& _] [5])] (rfm [1 2]))", "5"),
                ("(with-redefs [reduce (fn [& _] :r)] (rfm [1 2]))", ":r"),
                ("(ab1 -5)", "5"),
                (
                    "(with-redefs [clojure.core/__static* (fn [& _] :v)] (ab1 -5))",
                    ":v",
                ),
            ],
        );
    }

    #[test]
    fn reduce_shapes_decline_and_short_ranges_277() {
        // Multi-coll and non-literal maps decline the fold; short
        // ranges walk inline.
        rows_277(
            "(defn rf2 [a b] (reduce + 0 (map (fn [x y] (+ x y)) a b)))
             (defn rf3 [c] (reduce + 0 (map inc c)))
             (defn rf4 [c] (reduce + 0 (map (fn [x y] x) c)))
             (defn rr [n] (reduce (fn [a x] (+ a (* x x))) 0 (range n)))",
            &[
                ("(rf2 [1 2] [3 4])", "10"),
                ("(rf3 [1 2])", "5"),
                ("(rf4 [])", "0"),
                ("(rr 3)", "5"),
                ("(rr 10)", "285"),
            ],
        );
    }
}
