package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

type backupFile struct {
	path   string
	data   []byte
	mode   os.FileMode
	exists bool
}

func saveFile(path string) (backupFile, error) {
	b := backupFile{path: path}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return b, nil
		}
		return b, err
	}
	info, err := os.Stat(path)
	if err != nil {
		return b, err
	}
	b.data, b.mode, b.exists = data, info.Mode().Perm(), true
	return b, nil
}

func (b backupFile) restore() error {
	if !b.exists {
		if err := os.Remove(b.path); err != nil && !os.IsNotExist(err) {
			return err
		}
		return nil
	}
	return os.WriteFile(b.path, b.data, b.mode)
}

func replaceEnv(base []string, key, value string) []string {
	prefix := key + "="
	env := make([]string, 0, len(base)+1)
	for _, entry := range base {
		if !strings.HasPrefix(entry, prefix) {
			env = append(env, entry)
		}
	}
	return append(env, prefix+value)
}

func runCommand(dir string, env []string, stdout, stderr io.Writer, name string, args ...string) error {
	cmd := exec.CommandContext(commandContext, name, args...)
	if dir != "" {
		cmd.Dir = dir
	}
	if env != nil {
		cmd.Env = env
	}
	cmd.Stdout, cmd.Stderr = stdout, stderr
	return cmd.Run()
}

func runLogged(dir string, env []string, logPath, name string, args ...string) error {
	log, err := os.Create(logPath)
	if err != nil {
		return err
	}
	defer log.Close()
	return runCommand(dir, env, log, log, name, args...)
}

func runCaptured(dir string, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(commandContext, name, args...)
	if dir != "" {
		cmd.Dir = dir
	}
	return cmd.CombinedOutput()
}

func tailFile(path string, lines int) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	all := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if len(all) > lines {
		all = all[len(all)-lines:]
	}
	return strings.Join(all, "\n")
}

func copyFile(src, dst string) error {
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	return os.WriteFile(dst, data, 0o644)
}

func placeholderOrder(path, name string) error {
	data := fmt.Sprintf("/* Placeholder while scripts/ci/go/cmd/hot-text %s profiles. */\n"+
		"SECTIONS\n{\n  .text.hot :\n  {\n  }\n}\nINSERT BEFORE .text;\n", name)
	return os.WriteFile(path, []byte(data), 0o644)
}

func workloadFiles(dir string) ([]string, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.clj"))
	if err != nil {
		return nil, err
	}
	sort.Strings(files)
	return files, nil
}

func regenRun(args []string) (retErr error) {
	if len(args) < 1 || len(args) > 4 {
		return fmt.Errorf("usage: hot-text regen-run RUST_WORKSPACE [OUT.ld [PACKED.ld [BULK-PACKED.ld]]]")
	}
	root, err := findRepoRoot(".")
	if err != nil {
		return err
	}
	ws := args[0]
	if !filepath.IsAbs(ws) {
		ws = filepath.Join(root, ws)
	}
	ws, err = filepath.Abs(ws)
	if err != nil {
		return err
	}
	out := filepath.Join(ws, "hot-text.ld")
	if len(args) >= 2 {
		out = args[1]
		if !filepath.IsAbs(out) {
			out = filepath.Join(root, out)
		}
		out, err = filepath.Abs(out)
		if err != nil {
			return err
		}
	}
	packed := ""
	if len(args) >= 3 {
		packed = args[2]
		if !filepath.IsAbs(packed) {
			packed = filepath.Join(root, packed)
		}
		packed, err = filepath.Abs(packed)
		if err != nil {
			return err
		}
	}
	packedBulk := ""
	if len(args) == 4 {
		packedBulk = args[3]
		if !filepath.IsAbs(packedBulk) {
			packedBulk = filepath.Join(root, packedBulk)
		}
		packedBulk, err = filepath.Abs(packedBulk)
		if err != nil {
			return err
		}
	}
	order := filepath.Join(ws, "hot-text.ld")
	previous, err := saveFile(order)
	if err != nil {
		return err
	}
	restored := false
	defer func() {
		if !restored {
			if err := previous.restore(); err != nil {
				retErr = errors.Join(retErr, fmt.Errorf("restore %s: %w", order, err))
			}
		}
	}()
	work, err := os.MkdirTemp("", "hot-text-run-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(work)
	if err := placeholderOrder(order, "regen-run"); err != nil {
		return err
	}
	buildLog := filepath.Join(work, "build.log")
	fmt.Printf("== build %s --no-default-features (blank order)\n", ws)
	env := replaceEnv(os.Environ(), "CARGO_PROFILE_RELEASE_STRIP", "false")
	if err := runLogged(ws, env, buildLog, "cargo", "build", "--release", "--locked", "--no-default-features", "-p", "clojure-rs"); err != nil {
		return fmt.Errorf("cargo build failed:\n%s", tailFile(buildLog, 30))
	}
	bin := filepath.Join(ws, "target", "release", "clojure-rs")
	hotDir := filepath.Join(root, "scripts", "bench", "hot-text")
	shared, err := workloadFiles(filepath.Join(hotDir, "workloads"))
	if err != nil {
		return err
	}
	extra, err := workloadFiles(filepath.Join(hotDir, "run-workloads"))
	if err != nil {
		return err
	}
	if len(shared) == 0 {
		return fmt.Errorf("no shared hot-text workloads in %s", hotDir)
	}
	cgDir := filepath.Join(work, "cg")
	if err := os.MkdirAll(cgDir, 0o755); err != nil {
		return err
	}
	fmt.Println("== profile the workloads")
	sharedProfiles, err := profileRunWorkloads(bin, shared, "shared-", cgDir)
	if err != nil {
		return err
	}
	extraProfiles, err := profileRunWorkloads(bin, extra, "extra-", cgDir)
	if err != nil {
		return err
	}
	fmt.Println("== order")
	sharedOrder := filepath.Join(work, "shared.ld")
	if err := profileOrder(append([]string{bin, sharedOrder}, sharedProfiles...)); err != nil {
		return err
	}
	newOrder := filepath.Join(work, "new.ld")
	if len(extraProfiles) > 0 {
		extraOrder := filepath.Join(work, "extra.ld")
		if err := profileOrder(append([]string{bin, extraOrder}, extraProfiles...)); err != nil {
			return err
		}
		if err := mergeRunLayout(append([]string{bin, sharedOrder, extraOrder, newOrder}, sharedProfiles...)); err != nil {
			return err
		}
	} else if err := copyFile(sharedOrder, newOrder); err != nil {
		return err
	}
	if packed != "" {
		profiles := append(append([]string{}, sharedProfiles...), extraProfiles...)
		if err := packOrder(bin, profiles, packed, 0); err != nil {
			return err
		}
		if packedBulk != "" {
			if err := packOrder(bin, profiles, packedBulk, bulkBytes); err != nil {
				return err
			}
		}
	}
	if err := previous.restore(); err != nil {
		return err
	}
	restored = true
	return copyFile(newOrder, out)
}

func profileRunWorkloads(bin string, workloads []string, prefix, cgDir string) ([]string, error) {
	var profiles []string
	for _, workload := range workloads {
		name := prefix + strings.TrimSuffix(filepath.Base(workload), ".clj")
		profile := filepath.Join(cgDir, name+".cg")
		errPath := filepath.Join(filepath.Dir(cgDir), name+".err")
		errFile, err := os.Create(errPath)
		if err != nil {
			return nil, err
		}
		input, err := os.Open(os.DevNull)
		if err != nil {
			errFile.Close()
			return nil, err
		}
		cmd := exec.CommandContext(commandContext, "valgrind",
			"--tool=callgrind", "--demangle=no", "--dump-instr=no",
			"--callgrind-out-file="+profile, bin, "run", workload)
		cmd.Stdin, cmd.Stdout, cmd.Stderr = input, io.Discard, errFile
		err = cmd.Run()
		input.Close()
		errFile.Close()
		if err != nil {
			fmt.Fprintln(os.Stderr, tailFile(errPath, 5))
			return nil, fmt.Errorf("regen-run: workload %s failed", name)
		}
		profiles = append(profiles, profile)
		fmt.Printf("   %s\n", name)
	}
	return profiles, nil
}

func regenAOT(args []string) (retErr error) {
	if len(args) < 1 || len(args) > 3 {
		return fmt.Errorf("usage: hot-text regen-aot RUST_WORKSPACE [OUT.ld [OUT.dat]]")
	}
	root, err := findRepoRoot(".")
	if err != nil {
		return err
	}
	ws := args[0]
	if !filepath.IsAbs(ws) {
		ws = filepath.Join(root, ws)
	}
	ws, err = filepath.Abs(ws)
	if err != nil {
		return err
	}
	order := filepath.Join(ws, "hot-text-aot.ld")
	layout := filepath.Join(ws, "aot-layout.dat")
	out := order
	outLayout := layout
	if len(args) >= 2 {
		out = args[1]
		if !filepath.IsAbs(out) {
			out = filepath.Join(root, out)
		}
		out, err = filepath.Abs(out)
		if err != nil {
			return err
		}
	}
	if len(args) == 3 {
		outLayout = args[2]
		if !filepath.IsAbs(outLayout) {
			outLayout = filepath.Join(root, outLayout)
		}
		outLayout, err = filepath.Abs(outLayout)
		if err != nil {
			return err
		}
	}
	previousOrder, err := saveFile(order)
	if err != nil {
		return err
	}
	previousLayout, err := saveFile(layout)
	if err != nil {
		return err
	}
	restored := false
	restore := func() error {
		err1 := previousOrder.restore()
		err2 := previousLayout.restore()
		return errors.Join(err1, err2)
	}
	defer func() {
		if !restored {
			if err := restore(); err != nil {
				retErr = errors.Join(retErr, fmt.Errorf("restore embedded hot-text inputs: %w", err))
			}
		}
	}()
	work, err := os.MkdirTemp("", "hot-text-aot-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(work)
	buildLog := filepath.Join(work, "build.log")
	if err := placeholderOrder(order, "regen-aot"); err != nil {
		return err
	}
	if err := os.WriteFile(layout, nil, 0o644); err != nil {
		return err
	}
	fmt.Printf("== build %s (blank order)\n", ws)
	if err := runLogged(ws, nil, buildLog, "cargo", "build", "--release", "--locked", "-p", "clojure-rs"); err != nil {
		return fmt.Errorf("cargo build failed:\n%s", tailFile(buildLog, 30))
	}
	if err := runLogged(ws, nil, buildLog, "cargo", "rustc", "--release", "--locked", "-p", "clj-rt", "--crate-type", "staticlib"); err != nil {
		return fmt.Errorf("cargo rustc failed:\n%s", tailFile(buildLog, 30))
	}
	compiler := filepath.Join(ws, "target", "release", "clojure-rs")
	help, _ := runCaptured("", compiler, "build", "--help")
	var keep []string
	if bytes.Contains(help, []byte("--keep-symbols")) {
		keep = []string{"--keep-symbols"}
	}
	cgDir := filepath.Join(work, "cg")
	if err := os.MkdirAll(cgDir, 0o755); err != nil {
		return err
	}
	hotDir := filepath.Join(root, "scripts", "bench", "hot-text")
	workloads, err := workloadFiles(filepath.Join(hotDir, "workloads"))
	if err != nil {
		return err
	}
	aotWorkloads, err := workloadFiles(filepath.Join(hotDir, "aot-workloads"))
	if err != nil {
		return err
	}
	workloads = append(workloads, aotWorkloads...)
	fmt.Println("== profile the workloads")
	for _, w := range workloads {
		name := strings.TrimSuffix(filepath.Base(w), ".clj")
		input := strings.TrimSuffix(w, ".clj") + ".in"
		if _, err := os.Stat(input); os.IsNotExist(err) {
			input = os.DevNull
		}
		profile := filepath.Join(cgDir, name+".cg")
		errPath := filepath.Join(work, name+".err")
		if err := buildAOTProgram(compiler, keep, w, filepath.Join(work, "prog"), errPath); err != nil {
			fmt.Fprintln(os.Stderr, tailFile(errPath, 5))
			return fmt.Errorf("regen-aot: workload %s failed to compile", name)
		}
		if err := runValgrind(filepath.Join(work, "prog"), input, profile, errPath); err != nil {
			fmt.Fprintln(os.Stderr, tailFile(errPath, 5))
			return fmt.Errorf("regen-aot: workload %s failed", name)
		}
		fmt.Printf("   %s\n", name)
	}
	corpusDir := filepath.Join(root, "docs", "spec", "i259-native-compiler", "corpus")
	corpus, err := workloadFiles(corpusDir)
	if err != nil {
		return err
	}
	fmt.Println("== profile the compiler corpus")
	corpusProfiles := 0
	for _, src := range corpus {
		name := "corpus-" + strings.TrimSuffix(filepath.Base(src), ".clj")
		profile := filepath.Join(cgDir, name+".cg")
		errPath := filepath.Join(work, name+".err")
		if err := buildAOTProgram(compiler, keep, src, filepath.Join(work, "prog"), errPath); err != nil {
			continue
		}
		if err := runValgrind(filepath.Join(work, "prog"), os.DevNull, profile, errPath); err == nil {
			if err := os.WriteFile(filepath.Join(cgDir, name+".ran"), nil, 0o644); err != nil {
				return err
			}
			corpusProfiles++
		}
	}
	fmt.Printf("   %d corpus profiles\n", corpusProfiles)
	fmt.Println("== order")
	var archives []string
	for _, lib := range []string{"libc.a", "libm.a", "libgcc.a"} {
		path, err := exec.CommandContext(commandContext, "cc", "-print-file-name="+lib).Output()
		if err != nil {
			continue
		}
		name := strings.TrimSpace(string(path))
		if name == "" || name == lib {
			continue
		}
		if _, err := os.Stat(name); err == nil {
			archives = append(archives, name)
		}
	}
	profiles, err := filepath.Glob(filepath.Join(cgDir, "*.cg"))
	if err != nil {
		return err
	}
	newOrder := filepath.Join(work, "new.ld")
	orderArgs := make([]string, 0, 2*len(archives)+2+len(profiles))
	for _, archive := range archives {
		orderArgs = append(orderArgs, "--archive", archive)
	}
	orderArgs = append(orderArgs, filepath.Join(work, "prog"), newOrder)
	orderArgs = append(orderArgs, profiles...)
	if err := profileOrderFrom(orderArgs, "regen-aot"); err != nil {
		return err
	}
	var pairs []string
	for _, w := range workloads {
		name := strings.TrimSuffix(filepath.Base(w), ".clj")
		profile := filepath.Join(cgDir, name+".cg")
		if fileExistsNonempty(profile) {
			pairs = append(pairs, w+"="+profile)
		}
	}
	for _, src := range corpus {
		name := "corpus-" + strings.TrimSuffix(filepath.Base(src), ".clj")
		profile := filepath.Join(cgDir, name+".cg")
		if fileExistsNonempty(profile) && isRegularFile(filepath.Join(cgDir, name+".ran")) {
			pairs = append(pairs, src+"="+profile)
		}
	}
	newLayout := filepath.Join(work, "new.dat")
	if err := layoutDB(append([]string{"--sizes", filepath.Join(work, "prog"), newLayout}, pairs...)); err != nil {
		return err
	}
	if err := restore(); err != nil {
		return err
	}
	restored = true
	if err := copyFile(newOrder, out); err != nil {
		return err
	}
	return copyFile(newLayout, outLayout)
}

func buildAOTProgram(compiler string, keep []string, source, output, errPath string) error {
	errFile, err := os.Create(errPath)
	if err != nil {
		return err
	}
	args := append([]string{"build"}, keep...)
	args = append(args, source, "-o", output)
	err = runCommand("", nil, io.Discard, errFile, compiler, args...)
	errFile.Close()
	return err
}

func runValgrind(program, input, profile, errPath string) error {
	in, err := os.Open(input)
	if err != nil {
		return err
	}
	defer in.Close()
	errFile, err := os.OpenFile(errPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer errFile.Close()
	cmd := exec.CommandContext(commandContext, "valgrind",
		"--tool=callgrind", "--demangle=no", "--dump-instr=no",
		"--callgrind-out-file="+profile, program)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = in, io.Discard, errFile
	return cmd.Run()
}

func fileExistsNonempty(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Size() > 0
}

func isRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}
