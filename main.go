// aiprocguard — единый пользовательский страж процессов.
//
// Повторяет метод "Neural Resonance" из aivpn (микро-MLP следит за
// статистикой и по reconstruction error детектит аномалии), но в плоскости
// процессов: автоэнкодер 8→16→6→16→8 учится "нормальному" профилю процесса
// и подсвечивает RAM-флудинг (быстрый рост RSS) и CPU-зомби (спиннеры,
// дефункт-процессы).
//
// Веса обучаются в Python (train.py, numpy) и "консервируются" в бинарник
// через go:embed — рантайм-Python не нужен.
//
// Ключевое свойство модели: процесс, который простаивает (cpu≈0) и стабилен
// (рост RSS≈0), НИКОГДА не флагается, какой бы большой RSS ни был. Браузер
// на 4 ГБ без активности — норма. Сигнал аномалии — динамика, не размер.
//
//	Запуск:
//	  aiprocguard                  # демон, интерактив (спрашивает перед kill)
//	  aiprocguard --dry-run        # детект+лог, без kill и без prompt
//	  aiprocguard --auto-kill      # без интеррога, kill автоматически (для серверов)
//	  aiprocguard --weights w.json # hot-reload модели
//	  aiprocguard --once           # один проход, печать вердиктов, выход
package main

import (
	"bufio"
	"bytes"
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"io"
	"log"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"github.com/shirou/gopsutil/v3/mem"
	"github.com/shirou/gopsutil/v3/process"
)

//go:embed weights.json
var embeddedWeights []byte

// ============================ нейросеть ====================================

type layer struct {
	W [][]float32 `json:"w"`
	B []float32   `json:"b"`
}

type model struct {
	Layout           []int     `json:"layout"`
	Activation       string    `json:"activation"`
	OutputActivation string    `json:"output_activation"`
	FeatureNames     []string  `json:"feature_names"`
	Mean             []float32 `json:"mean"`
	Std              []float32 `json:"std"`
	Threshold        float32   `json:"threshold"`
	Layers           []layer   `json:"layers"`
}

func loadModelBytes(b []byte) (*model, error) {
	var m model
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("decode weights: %w", err)
	}
	if len(m.Layers) == 0 || len(m.Mean) == 0 || m.Threshold <= 0 {
		return nil, fmt.Errorf("invalid model")
	}
	return &m, nil
}

func (m *model) normalise(x []float32) []float32 {
	out := make([]float32, len(x))
	for i := range x {
		out[i] = (x[i] - m.Mean[i]) / m.Std[i]
	}
	return out
}

func (m *model) forward(x []float32) []float32 {
	a := x
	for li, lr := range m.Layers {
		out := make([]float32, len(lr.B))
		for j := range lr.B {
			s := lr.B[j]
			for i := range a {
				s += a[i] * lr.W[i][j]
			}
			out[j] = s
		}
		if li < len(m.Layers)-1 {
			for j := range out {
				if out[j] < 0 {
					out[j] = 0
				}
			}
		} else if m.OutputActivation == "tanh" {
			for j := range out {
				out[j] = float32(math.Tanh(float64(out[j])))
			}
		}
		a = out
	}
	return a
}

func (m *model) isAnomaly(x []float32) (bool, float32) {
	norm := m.normalise(x)
	recon := m.forward(norm)
	var sum float32
	for i := range norm {
		d := recon[i] - norm[i]
		sum += d * d
	}
	s := sum / float32(len(norm))
	return s > m.Threshold, s
}

// ============================ сбор метрик ==================================

type sample struct {
	PID          int32
	PPID         int32
	Name         string
	Username     string
	State        string
	CPUPct       float64
	MemPct       float64
	RSSBytes     float64
	Threads      int
	AgeSeconds   float64
	IOBytesPerS  float64
	RSSGrowthBps float64
	Features     []float32
}

type prevState struct {
	cpuTime, rss, ioBytes, cpuPct float64
}

type collector struct {
	prev     map[int32]*prevState
	prevTime time.Time
	hostRAM  uint64
}

func newCollector() *collector { return &collector{prev: make(map[int32]*prevState)} }

func (c *collector) collect() ([]sample, error) {
	procs, err := process.Processes()
	if err != nil {
		return nil, fmt.Errorf("list processes: %w", err)
	}
	now := time.Now()
	dt := 1.0
	if !c.prevTime.IsZero() {
		dt = now.Sub(c.prevTime).Seconds()
	}
	if dt <= 0 {
		dt = 1e-3
	}

	type result struct {
		s  sample
		st *prevState
	}
	resCh := make(chan result, len(procs))
	jobs := make(chan *process.Process, len(procs))
	w := runtime.NumCPU()
	if w > 16 {
		w = 16
	}
	if w < 1 {
		w = 1
	}
	var wg sync.WaitGroup
	for i := 0; i < w; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range jobs {
				s, st := snapshot(p, c.prev, dt)
				resCh <- result{s, st}
			}
		}()
	}
	for _, p := range procs {
		jobs <- p
	}
	close(jobs)

	out := make([]sample, 0, len(procs))
	next := make(map[int32]*prevState, len(procs))
	for i := 0; i < len(procs); i++ {
		r := <-resCh
		out = append(out, r.s)
		next[r.s.PID] = r.st
	}
	wg.Wait()
	c.prev = next
	c.prevTime = now
	return out, nil
}

func snapshot(p *process.Process, prev map[int32]*prevState, dt float64) (sample, *prevState) {
	pid := p.Pid
	name := safeName(p)
	username, _ := p.Username()
	ppid, _ := p.Ppid()
	status, _ := p.Status()
	state := ""
	if len(status) > 0 {
		state = status[0]
	}
	var rss float64
	if mi, err := p.MemoryInfo(); err == nil && mi != nil {
		rss = float64(mi.RSS)
	}
	memPct, _ := p.MemoryPercent()
	if math.IsNaN(float64(memPct)) {
		memPct = 0
	}
	threads := 0
	if nt, err := p.NumThreads(); err == nil {
		threads = int(nt)
	}
	age := 0.0
	if ct, err := p.CreateTime(); err == nil {
		age = time.Since(time.UnixMilli(ct)).Seconds()
		if age < 0 {
			age = 0
		}
	}
	cpuTime := 0.0
	if t, err := p.Times(); err == nil {
		cpuTime = t.User + t.System
	}
	ioBytes := 0.0
	if runtime.GOOS != "darwin" {
		if io, err := p.IOCounters(); err == nil && io != nil {
			ioBytes = float64(io.ReadBytes + io.WriteBytes)
		}
	}
	var cpuPct, rssGrowth, ioRate, cpuDelta float64
	st := &prevState{cpuTime: cpuTime, rss: rss, ioBytes: ioBytes}
	if pr, ok := prev[pid]; ok {
		cpuPct = (cpuTime - pr.cpuTime) / dt * 100.0
		rssGrowth = (rss - pr.rss) / dt
		ioRate = (ioBytes - pr.ioBytes) / dt
		cpuDelta = cpuPct - pr.cpuPct
		st.cpuPct = cpuPct
	}
	if cpuPct < 0 {
		cpuPct = 0
	}
	s := sample{
		PID: pid, PPID: ppid, Name: name, Username: username, State: state,
		CPUPct: cpuPct, MemPct: float64(memPct), RSSBytes: rss,
		Threads: threads, AgeSeconds: age, IOBytesPerS: ioRate,
		RSSGrowthBps: rssGrowth,
		Features: toFeatures(cpuPct, float64(memPct), rss, rssGrowth, cpuDelta,
			float64(threads), age, ioRate),
	}
	return s, st
}

// toFeatures повторяет train.py:_to_features побитово.
func toFeatures(cpuPct, memPct, rssBytes, rssGrowthBps, cpuDelta, threads, ageS, ioBps float64) []float32 {
	rssMB := rssBytes / (1024 * 1024)
	rssGrowthMB := rssGrowthBps / (1024 * 1024)
	clip := func(x float64) float32 {
		if x > 10 {
			x = 10
		}
		if x < -10 {
			x = -10
		}
		return float32(x)
	}
	f := []float64{
		math.Log1p(math.Max(cpuPct, 0)),
		math.Log1p(math.Max(memPct, 0)),
		math.Log1p(math.Max(rssMB, 0)),
		math.Copysign(math.Log1p(math.Abs(rssGrowthMB)), rssGrowthMB),
		cpuDelta,
		math.Log1p(math.Max(threads, 0)),
		math.Log1p(math.Max(ageS, 0)),
		math.Log1p(math.Max(ioBps, 0)),
	}
	return []float32{clip(f[0]), clip(f[1]), clip(f[2]), clip(f[3]), clip(f[4]), clip(f[5]), clip(f[6]), clip(f[7])}
}

func safeName(p *process.Process) string {
	if n, err := p.Name(); err == nil && n != "" {
		return n
	}
	if exe, err := p.Exe(); err == nil && exe != "" {
		if i := strings.LastIndexByte(exe, '/'); i >= 0 {
			return exe[i+1:]
		}
		return exe
	}
	return fmt.Sprintf("pid:%d", p.Pid)
}

func (c *collector) hostMem() uint64 {
	if c.hostRAM > 0 {
		return c.hostRAM
	}
	if m, err := mem.VirtualMemory(); err == nil && m != nil {
		c.hostRAM = m.Total
		return m.Total
	}
	return 16 * 1024 * 1024 * 1024
}

func isSelf(pid int32) bool { return pid == int32(os.Getpid()) }

// ============================ детектор =====================================

type reason string

const (
	rNeuralFlood  reason = "neural_ram_flood"
	rNeuralCPU    reason = "neural_cpu_runaway"
	rZombie       reason = "zombie_state"
	rCPUSustained reason = "cpu_sustained_hog"
	rMemBloat     reason = "memory_bloat"
)

type severity int

const (
	sevWarn severity = iota
	sevCritical
)

type verdict struct {
	sample
	score    float32
	reasons  []reason
	severity severity
}

type config struct {
	zombieMinAge       time.Duration
	cpuSustainedPct    float64
	cpuSustainedWindow time.Duration
	memBloatFrac       float64
	neuralMargin       float32
	confirmSamples     int
	selfExempt         bool
	whitelistExact     map[string]struct{}
	whitelistSub       []string
}

func defaultConfig() config {
	return config{
		zombieMinAge: 5 * time.Second, cpuSustainedPct: 95.0,
		cpuSustainedWindow: 30 * time.Second, memBloatFrac: 0.55,
		neuralMargin: 2.0, confirmSamples: 2, selfExempt: true,
		whitelistExact: map[string]struct{}{},
		// Системные демоны macOS/Linux/Windows — никогда не трогать.
		// Они регулярно всплескивают cpu/память по легитимным причинам.
		whitelistSub: []string{
			"kernel", "WindowServer", "launchd", "systemd", "dbus",
			"routined", "NotificationCenter", "talagentd", "mds", "mdworker",
			"spotlight", "coreservicesd", "loginwindow", "Finder", "Dock",
			"coreaudio", "AirPlay", "bluetoothd", "thermalmonitord", "aggregated",
			"cloudd", "sharingd", "cfprefsd", "iCloud", "photoanalysisd",
			"distnoted", "secinitd", "trustd", "amfid", "logd", "UserEventAgent",
			"searchpartyd", "locationd", "rapportd", "wifianalyticsd",
			"system_stats", "perfmonitord", "powerd", "configd",
		},
	}
}

type pidHist struct {
	cpuHighSince time.Time
	zombieSince  time.Time
	neuralStreak int
}

type engine struct {
	cfg   config
	model atomic.Pointer[model] // hot-swap: ретрейн меняет веса без остановки детектора
	hist  map[int32]*pidHist
}

func newEngine(m *model, cfg config) *engine {
	if cfg.neuralMargin <= 0 {
		cfg.neuralMargin = 2.0
	}
	if cfg.confirmSamples <= 0 {
		cfg.confirmSamples = 2
	}
	e := &engine{cfg: cfg, hist: make(map[int32]*pidHist)}
	e.model.Store(m)
	return e
}

func (e *engine) swapModel(m *model) { e.model.Store(m) }

func (e *engine) detect(samples []sample, now time.Time) []verdict {
	m := e.model.Load()
	var out []verdict
	for _, s := range samples {
		if e.cfg.selfExempt && isSelf(s.PID) {
			continue
		}
		if e.whitelisted(s.Name) {
			continue
		}
		h := e.hist[s.PID]
		if h == nil {
			h = &pidHist{}
			e.hist[s.PID] = h
		}
		var reasons []reason
		var score float32

		// 1) Нейро-автоэнкодер. confirmSamples подряд — отсеивает всплески.
		if m != nil {
			anom, sc := m.isAnomaly(s.Features)
			score = sc
			if anom {
				h.neuralStreak++
			} else {
				h.neuralStreak = 0
			}
			if h.neuralStreak >= e.cfg.confirmSamples {
				// Флудинг = РОСТ RSS, не абсолютный размер.
				if s.RSSGrowthBps > 5*1024*1024 {
					reasons = append(reasons, rNeuralFlood)
				} else {
					reasons = append(reasons, rNeuralCPU)
				}
			}
		}
		// 2) Зомби (state Z), задержавшийся.
		if isZombie(s.State) && s.AgeSeconds > e.cfg.zombieMinAge.Seconds() {
			if h.zombieSince.IsZero() {
				h.zombieSince = now
			}
			if now.Sub(h.zombieSince) >= e.cfg.zombieMinAge {
				reasons = append(reasons, rZombie)
			}
		} else {
			h.zombieSince = time.Time{}
		}
		// 3) Устойчивый CPU-хог.
		if s.CPUPct >= e.cfg.cpuSustainedPct && s.AgeSeconds > e.cfg.cpuSustainedWindow.Seconds() {
			if h.cpuHighSince.IsZero() {
				h.cpuHighSince = now
			}
			if now.Sub(h.cpuHighSince) >= e.cfg.cpuSustainedWindow {
				reasons = append(reasons, rCPUSustained)
			}
		} else {
			h.cpuHighSince = time.Time{}
		}
		// 4) Доля RSS от всей RAM.
		if s.MemPct/100.0 >= e.cfg.memBloatFrac {
			reasons = append(reasons, rMemBloat)
		}
		if len(reasons) == 0 {
			continue
		}
		v := verdict{sample: s, score: score, reasons: reasons}
		v.severity = e.severity(v, m)
		out = append(out, v)
	}
	seen := make(map[int32]struct{}, len(samples))
	for _, s := range samples {
		seen[s.PID] = struct{}{}
	}
	for pid := range e.hist {
		if _, ok := seen[pid]; !ok {
			delete(e.hist, pid)
		}
	}
	return out
}

func (e *engine) severity(v verdict, m *model) severity {
	// Критичность определяется только rule-based причинами с устойчивым
	// вредом. Нейро-score САМ ПО СЕБЕ никогда не делает вердикт критическим
	// — нейросеть оповещает, а убивает только rule-based доказательство.
	sev := sevWarn
	for _, r := range v.reasons {
		switch r {
		case rNeuralFlood:
			// флуд критичен только при активном росте RSS, не при большом
			// но стабильном RSS
			if v.RSSGrowthBps > 50*1024*1024 {
				sev = sevCritical
			}
		case rMemBloat:
			// большой стабильный RSS — не критично (браузер на 60% RAM норм)
		}
	}
	return sev
}

func (e *engine) whitelisted(name string) bool {
	if name == "" {
		return false
	}
	if _, ok := e.cfg.whitelistExact[name]; ok {
		return true
	}
	nl := strings.ToLower(name)
	for _, sub := range e.cfg.whitelistSub {
		if strings.Contains(nl, strings.ToLower(sub)) {
			return true
		}
	}
	return false
}

func isZombie(state string) bool {
	switch state {
	case "Z", "zombie", "Z+", "X", "x":
		return true
	}
	return false
}

// ============================ уведомления ==================================

type notifier interface {
	send(title, body string) error
}

// rateLimitedNotifier оборачивает базовый нотификатор и подавляет спам:
// не чаще одного уведомления на pid за cooldown. Сев=warn по умолчанию
// вообще не доходит до десктопа (только лог) — иначе любой нейро-всплеск
// каждые 2с заливал бы рабочий стол.
type rateLimitedNotifier struct {
	inner      notifier
	cooldown   time.Duration
	lastNotify map[int32]time.Time
}

func newRateLimitedNotifier(inner notifier, cooldown time.Duration) *rateLimitedNotifier {
	return &rateLimitedNotifier{inner: inner, cooldown: cooldown, lastNotify: make(map[int32]time.Time)}
}

func (r *rateLimitedNotifier) send(title, body string) error { return r.inner.send(title, body) }

// allow возвращает true, если для pid пора снова слать уведомление.
func (r *rateLimitedNotifier) allow(pid int32, now time.Time) bool {
	last, ok := r.lastNotify[pid]
	if !ok || now.Sub(last) >= r.cooldown {
		r.lastNotify[pid] = now
		return true
	}
	return false
}

func defaultNotifier() notifier {
	switch runtime.GOOS {
	case "darwin":
		return darwinNotifier{}
	case "linux":
		return linuxNotifier{}
	case "windows":
		return winNotifier{}
	}
	return logNotifier{}
}

type darwinNotifier struct{}

func (darwinNotifier) send(title, body string) error {
	script := fmt.Sprintf(`display notification %q with title %q`,
		strings.ReplaceAll(body, `"`, `\"`),
		strings.ReplaceAll(title, `"`, `\"`))
	return exec.Command("osascript", "-e", script).Run()
}

type linuxNotifier struct{}

func (linuxNotifier) send(title, body string) error {
	if _, err := exec.LookPath("notify-send"); err != nil {
		return err
	}
	return exec.Command("notify-send", title, body).Run()
}

type winNotifier struct{}

func (winNotifier) send(title, body string) error {
	ps := fmt.Sprintf(
		`[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime]|Out-Null;`+
			`$x=[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText01);`+
			`$x.GetElementsByTagName('text').Item(0).AppendChild($x.CreateTextNode('%s'))|Out-Null;`+
			`[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('aiprocguard').Show((New-Object Windows.UI.Notifications.ToastNotification $x))`,
		strings.ReplaceAll(title+": "+body, "'", "&apos;"))
	return exec.Command("powershell", "-NoProfile", "-Command", ps).Run()
}

type logNotifier struct{}

func (logNotifier) send(title, body string) error { return nil }

// ============================ ликвидация ===================================

type killOpts struct{ grace time.Duration }

func defaultKillOpts() killOpts { return killOpts{grace: 3 * time.Second} }

func terminate(pid int, opts killOpts) error {
	if pid <= 0 {
		return fmt.Errorf("kill: invalid pid %d", pid)
	}
	if pid == os.Getpid() {
		return fmt.Errorf("kill: refusing to terminate self")
	}
	if runtime.GOOS == "windows" {
		return exec.Command("taskkill", "/F", "/T", "/PID", fmt.Sprint(pid)).Run()
	}
	_ = signalGroup(pid, syscall.SIGTERM)
	if err := syscall.Kill(pid, syscall.SIGTERM); err != nil {
		if isAlreadyDead(err) {
			return nil
		}
		return fmt.Errorf("kill: SIGTERM pid %d: %w", pid, err)
	}
	deadline := time.Now().Add(opts.grace)
	for time.Now().Before(deadline) {
		if err := syscall.Kill(pid, 0); err != nil && isAlreadyDead(err) {
			return nil
		}
		time.Sleep(50 * time.Millisecond)
	}
	_ = signalGroup(pid, syscall.SIGKILL)
	if err := syscall.Kill(pid, syscall.SIGKILL); err != nil {
		if isAlreadyDead(err) {
			return nil
		}
		return fmt.Errorf("kill: SIGKILL pid %d: %w", pid, err)
	}
	return nil
}

func signalGroup(pid int, sig syscall.Signal) error { return syscall.Kill(-pid, sig) }

func isAlreadyDead(err error) bool {
	if err == nil {
		return false
	}
	return err == syscall.ESRCH || err.Error() == "no such process"
}

// killTree убивает всё дерево процесса: поднимается до верхнего
// пользовательского предка (останавливаясь перед launchd/init/kernel) и
// сносит всё поддерево целиком — иначе спавнер-родитель тут же плодит
// новые нагрузки. Сам страж и pid 1 никогда не трогаются.
func killTree(rootPID int, opts killOpts) (killed []int, err error) {
	if rootPID <= 0 || rootPID == os.Getpid() {
		return nil, fmt.Errorf("killTree: invalid/self pid %d", rootPID)
	}
	// Свежий снимок таблицы процессов для построения дерева.
	procs, perr := process.Processes()
	if perr != nil {
		// fallback: один pid
		if e := terminate(rootPID, opts); e != nil {
			return nil, e
		}
		return []int{rootPID}, nil
	}
	ppidOf := make(map[int32]int32)
	nameOf := make(map[int32]string)
	for _, p := range procs {
		pid := p.Pid
		pp, _ := p.Ppid()
		ppidOf[pid] = pp
		nameOf[pid] = safeName(p)
	}

	// Поднимаемся вверх до верхнего предка, НЕ являющегося оболочкой/
	// терминалом/системным демоном. Таким образом spawner убивается вместе
	// с потомками, а интерактивный терминал, из которого его запустили — нет.
	cur := int32(rootPID)
	root := cur
	for {
		pp, ok := ppidOf[cur]
		if !ok || pp <= 1 {
			break
		}
		pname := nameOf[pp]
		if isSystemAncestor(pp, pname) || isShellOrTerminal(pname) {
			break // дальше — терминал/демон: не трогаем, cur — корень дерева
		}
		if pp == int32(os.Getppid()) {
			// не поднимаемся выше родителя самого стража (нашей оболочки)
			break
		}
		root = pp
		cur = pp
	}

	// Собираем всех потомков root (BFS) — накрывает исходный pid и его сиблингов.
	childrenOf := make(map[int32][]int32)
	for pid, pp := range ppidOf {
		childrenOf[pp] = append(childrenOf[pp], pid)
	}
	targets := map[int32]bool{root: true, int32(rootPID): true}
	queue := []int32{root}
	for len(queue) > 0 {
		n := queue[0]
		queue = queue[1:]
		for _, c := range childrenOf[n] {
			if !targets[c] {
				targets[c] = true
				queue = append(queue, c)
			}
		}
	}

	// Формируем список жертв, исключая pid 1 и сам страж.
	var pids []int
	for pid := range targets {
		if pid <= 1 || pid == int32(os.Getpid()) {
			continue
		}
		pids = append(pids, int(pid))
	}

	// SIGTERM всем, ждём grace, SIGKILl выживших.
	for _, pid := range pids {
		_ = syscall.Kill(pid, syscall.SIGTERM)
	}
	deadline := time.Now().Add(opts.grace)
	for time.Now().Before(deadline) {
		alive := false
		for _, pid := range pids {
			if syscall.Kill(pid, 0) == nil {
				alive = true
			}
		}
		if !alive {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	for _, pid := range pids {
		if syscall.Kill(pid, 0) == nil {
			_ = syscall.Kill(pid, syscall.SIGKILL)
		}
		killed = append(killed, pid)
	}
	return killed, nil
}

// isSystemAncestor — предок, выше которого не поднимаемся (демоны инициализации).
func isSystemAncestor(pid int32, name string) bool {
	if pid <= 1 {
		return true
	}
	switch name {
	case "launchd", "launchd_init", "kernel_task", "WindowServer",
		"init", "systemd", "systemd-journald", "sbin/init":
		return true
	}
	return false
}

// isShellOrTerminal — интерактивная оболочка или эмулятор терминала.
// killTree останавливается перед ними: spawner убивается, терминал пользователя — нет.
func isShellOrTerminal(name string) bool {
	if name == "" {
		return false
	}
	base := name
	if i := strings.LastIndexByte(name, '/'); i >= 0 {
		base = name[i+1:]
	}
	switch base {
	// оболочки
	case "bash", "zsh", "sh", "dash", "fish", "tcsh", "csh", "ksh", "ash", "mksh":
		return true
	// эмуляторы терминала / мультиплексоры
	case "Terminal", "iTerm2", "iTerm", "alacritty", "kitty", "wezterm",
		"gnome-terminal", "gnome-terminal-server", "xterm", "konsole",
		"tmux", "screen", "tilix", "terminator", "lxterminal", "rxvt",
		"WindowsTerminal", "cmd", "powershell", "pwsh":
		return true
	}
	return false
}

// ============================ интерактивный спрос ==========================
//
// По умолчанию страж НЕ убивает автоматически — на критический вердикт он
// спрашивает пользователя в терминале: [y/N/e]. Это безопаснее авто-убийства
// (которое ранее ложилось на системные демоны) и полезнее dry-run (который
// вообще ничего не предотвращает). Режим --auto-kill выключает prompt для
// серверов/безлюдных машин.

type promptAction int

const (
	actKill promptAction = iota
	actSkip
	actExclude
)

// stdinReader — одна фоновая горутина читает stdin построчно, без утечек
// при таймаутах prompt'а.
type stdinReader struct {
	ch          chan string
	ready       chan struct{}
	lastTimeout bool
}

func newStdinReader() *stdinReader {
	r := &stdinReader{
		ch:    make(chan string, 1),
		ready: make(chan struct{}, 1),
	}
	go func() {
		br := bufio.NewReader(os.Stdin)
		for {
			<-r.ready
			line, err := br.ReadString('\n')
			if line != "" {
				select {
				case r.ch <- strings.TrimSpace(line):
				default:
				}
			}
			if err != nil {
				return
			}
		}
	}()
	return r
}

func (r *stdinReader) read(timeout time.Duration) (string, bool) {
	hadTimeout := r.lastTimeout
	r.lastTimeout = false

	// Очистить stale
	select {
	case <-r.ch:
	default:
	}
	// Сигнал: начинай читать
	select {
	case r.ready <- struct{}{}:
	default:
	}
	// Если предыдущий промт таймаутил — старый ReadString ещё жив
	// и может перехватить ввод. Ждём 300мс, выбрасываем stale.
	if hadTimeout {
		select {
		case <-r.ch:
		case <-time.After(300 * time.Millisecond):
		}
		select {
		case r.ready <- struct{}{}:
		default:
		}
	}
	// Ждём свежий ввод
	select {
	case s, ok := <-r.ch:
		return s, ok
	case <-time.After(timeout):
		r.lastTimeout = true
		return "", false
	}
}

type prompter struct {
	mu         sync.Mutex
	sr         *stdinReader
	state      map[int32]time.Time
	excluded   map[string]struct{}
	cooldown   time.Duration
	timeout    time.Duration
	threshold  float32
	dialog     bool
	dec        *decisionEngine
	warmupDone func() bool
}

func newPrompter(sr *stdinReader, thr float32, dialog bool, dec *decisionEngine, warmupDone func() bool) *prompter {
	return &prompter{
		sr: sr, state: make(map[int32]time.Time),
		excluded: make(map[string]struct{}),
		cooldown: 60 * time.Second, timeout: 120 * time.Second,
		threshold: thr, dialog: dialog, dec: dec, warmupDone: warmupDone,
	}
}

// ask показывает prompt для вердикта и ждёт ответ пользователя.
// Сначала проверяет decisionEngine (фаза 1: name-based, фаза 2: k-NN).
// Если решение автоматическое — промт не показывается.
func (p *prompter) ask(v verdict) promptAction {
	p.mu.Lock()
	if _, ok := p.excluded[v.Name]; ok {
		p.mu.Unlock()
		return actSkip
	}
	if last, ok := p.state[v.PID]; ok && time.Since(last) < p.cooldown {
		p.mu.Unlock()
		return actSkip
	}
	p.state[v.PID] = time.Now()
	p.mu.Unlock()

	// Проверка: можно ли решить автоматически? (фаза 1 / фаза 2)
	if p.dec != nil {
		warmupDone := p.warmupDone != nil && p.warmupDone()
		action, conf, source := p.dec.decide(v.Name, v.Features, warmupDone)
		if action == "kill" {
			log.Printf("%s %s (pid %d) → AUTO-KILL [%s conf=%.0f%%]",
				paint(cCrit, "⚠"), v.Name, v.PID, source, conf*100)
			p.mu.Lock()
			delete(p.state, v.PID)
			p.mu.Unlock()
			return actKill
		}
		if action == "skip" {
			log.Printf("%s %s (pid %d) → AUTO-SKIP [%s conf=%.0f%%]",
				paint(cInfo, "○"), v.Name, v.PID, source, conf*100)
			return actSkip
		}
	}

	// Логируем детали вердикта
	log.Printf("%s %s (pid %d, parent %d) cpu=%.0f%% mem=%.0f%% rss=%.0fMB score=%.1f причины=%s",
		paint(cCrit, "⚠ КРИТИЧНО"), v.Name, v.PID, v.PPID,
		v.CPUPct, v.MemPct, v.RSSBytes/1e6, v.score, reasonsStr(v.reasons))

	// GUI диалог для фонового режима (--no-interact)
	if p.dialog {
		return p.askDialog(v)
	}

	// Терминальный prompt — прямой вывод, без TUI-интеграции
	promptText := fmt.Sprintf("УБИТЬ дерево %s (pid %d)? [y/N/e] (%s): ", v.Name, v.PID, p.timeout)
	// TUI паузится (не перерисовывает), промт пишем прямо в терминал
	nb.mu.Lock()
	nb.paused = true
	nb.mu.Unlock()
	fmt.Fprintf(os.Stderr, "\n%s\n> ", paint(cCrit, promptText))

	line, ok := p.sr.read(p.timeout)

	// Очистка промта, TUI возобновляется
	fmt.Fprintf(os.Stderr, "\033[A\033[K\033[A\033[K") // стираем промт
	nb.mu.Lock()
	nb.paused = false
	nb.mu.Unlock()
	if !ok {
		log.Printf("%s", paint(cInfo, "(таймаут — пропуск)"))
		p.mu.Lock()
		p.state[v.PID] = time.Now().Add(-50 * time.Second)
		p.mu.Unlock()
		return actSkip
	}
	switch strings.ToLower(line) {
	case "y", "yes", "д", "ду":
		p.mu.Lock()
		delete(p.state, v.PID)
		p.mu.Unlock()
		if p.dec != nil {
			p.dec.record(v.Name, v.Features, "kill")
		}
		log.Printf("→ убить + запомнено")
		return actKill
	case "e", "exclude", "и":
		p.mu.Lock()
		p.excluded[v.Name] = struct{}{}
		delete(p.state, v.PID)
		p.mu.Unlock()
		if p.dec != nil {
			p.dec.record(v.Name, v.Features, "skip")
		}
		log.Printf("→ %s исключён + запомнено", v.Name)
		return actExclude
	default:
		log.Printf("→ пропуск (одноразово)")
		return actSkip
	}
}

// askDialog — промт через диалог рабочего стола (macOS osascript / Linux zenity).
// Работает даже когда терминал в фоне.
func (p *prompter) askDialog(v verdict) promptAction {
	msg := fmt.Sprintf("УБИТЬ %s (pid %d)?\\n\\ncpu=%.0f%% mem=%.0f%% rss=%.0fMB\\nпричины: %s",
		v.Name, v.PID, v.CPUPct, v.MemPct, v.RSSBytes/1e6, reasonsStr(v.reasons))

	switch runtime.GOOS {
	case "darwin":
		script := fmt.Sprintf(`display dialog "%s" buttons {"Да","Нет","Исключить"} default button "Нет" with title "ЗАЩИТНИК — ликвидация"`, msg)
		out, err := exec.Command("osascript", "-e", script).Output()
		if err != nil {
			log.Printf("→ диалог отменён: %v", err)
			return actSkip
		}
		result := strings.TrimSpace(string(out))
		if strings.Contains(result, "Да") {
			log.Printf("→ пользователь подтвердил kill (диалог)")
			return actKill
		}
		if strings.Contains(result, "Исключить") {
			p.mu.Lock()
			p.excluded[v.Name] = struct{}{}
			p.mu.Unlock()
			log.Printf("→ %s исключён (диалог)", v.Name)
			return actExclude
		}
		log.Printf("→ пропуск (диалог)")
		return actSkip
	case "linux":
		err := exec.Command("zenity", "--question", "--title=ЗАЩИТНИК",
			fmt.Sprintf("--text=%s", msg)).Run()
		if err == nil {
			return actKill
		}
		return actSkip
	}
	return actSkip
}

// excludedNames возвращает список исключенных имён (для лога).
func (p *prompter) excludedNames() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]string, 0, len(p.excluded))
	for n := range p.excluded {
		out = append(out, n)
	}
	return out
}

// ============================ цвета вывода =================================

// ANSI-коды для приятной окраски: info — серый, warn — жёлтый,
// critical — мягкий терракотовый (не кричащий красный), kill — зелёный.
// Автовыключение, если stderr не терминал (pipe/файл).
var useColor = isTTY(os.Stderr)

const (
	cReset = "\033[0m"
	cInfo  = "\033[90m"       // серый
	cWarn  = "\033[33m"       // жёлтый
	cCrit  = "\033[38;5;173m" // мягкий терракот/лосось
	cKill  = "\033[32m"       // зелёный
	cBold  = "\033[1m"
)

func paint(c, s string) string {
	if !useColor {
		return s
	}
	return c + s + cReset
}

func isTTY(f *os.File) bool {
	fi, err := f.Stat()
	if err != nil {
		return false
	}
	return (fi.Mode() & os.ModeCharDevice) != 0
}

// ============================ GIF-движок ===================================
//
// Два режима:
// 1. iTerm2 inline image — терминал сам проигрывает GIF в полном качестве.
//    GIF отправляется один раз, iTerm2 анимирует нативно. Без лагов.
// 2. Fallback: ASCII-ниндзя (если терминал не поддерживает inline images).

// isITerm2 проверяет поддержку inline image protocol.
func isITerm2() bool {
	return os.Getenv("TERM_PROGRAM") == "iTerm.app" ||
		os.Getenv("LC_TERMINAL") == "iTerm2"
}

// sendInlineImage отправляет GIF через iTerm2 inline image protocol.
// iTerm2 отображает и анимирует GIF нативно — без потери качества.
func sendInlineImage(path string, widthChars int) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	encoded := base64.StdEncoding.EncodeToString(data)
	// iTerm2 OSC 1337 File protocol
	fmt.Fprintf(os.Stderr, "\033]1337;File=inline=1;width=%d:preserveAspectRatio=1:%s\007",
		widthChars, encoded)
	return nil
}

type gifArt struct {
	frames  [][]string
	nframes int
	path    string // путь к файлу для inline mode
}

// loadGIF загружает GIF, масштабирует до maxW×maxH (в символах) и
// преобразует каждый кадр в массив строк с ANSI truecolor.
func loadGIF(path string, maxW, maxH int) *gifArt {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	var buf bytes.Buffer
	if _, err := io.Copy(&buf, f); err != nil {
		return nil
	}
	g, err := gif.DecodeAll(bytes.NewReader(buf.Bytes()))
	if err != nil {
		return nil
	}
	srcW, srcH := g.Config.Width, g.Config.Height
	if srcW == 0 || srcH == 0 {
		return nil
	}
	// half-blocks: maxW символов = maxW пикселей по ширине,
	// maxH символов = maxH*2 пикселей по высоте
	pxW, pxH := maxW, maxH*2
	scale := math.Min(float64(pxW)/float64(srcW), float64(pxH)/float64(srcH))
	if scale > 1 {
		scale = 1
	}
	dstW := int(float64(srcW) * scale)
	dstH := int(float64(srcH) * scale)
	if dstW < 1 {
		dstW = 1
	}
	if dstH < 1 {
		dstH = 1
	}

	// Канва для композиции кадров (GIF disposal)
	canvas := image.NewRGBA(image.Rect(0, 0, srcW, srcH))
	var saved *image.RGBA

	art := &gifArt{frames: make([][]string, len(g.Image)), nframes: len(g.Image), path: path}
	for idx, img := range g.Image {
		// disposal предыдущего кадра
		if idx > 0 {
			switch g.Disposal[idx-1] {
			case gif.DisposalBackground:
				// очистить rect предыдущего кадра
				pr := g.Image[idx-1].Bounds()
				for y := pr.Min.Y; y < pr.Max.Y; y++ {
					for x := pr.Min.X; x < pr.Max.X; x++ {
						canvas.SetRGBA(x, y, color.RGBA{0, 0, 0, 0})
					}
				}
			case gif.DisposalPrevious:
				if saved != nil {
					copy(canvas.Pix, saved.Pix)
				}
			}
		}
		// сохранение для DisposalPrevious
		if idx < len(g.Disposal) && g.Disposal[idx] == gif.DisposalPrevious {
			saved = image.NewRGBA(canvas.Rect)
			copy(saved.Pix, canvas.Pix)
		}
		// рисуем текущий кадр на канву
		b := img.Bounds()
		for y := b.Min.Y; y < b.Max.Y; y++ {
			for x := b.Min.X; x < b.Max.X; x++ {
				c := img.At(x, y)
				_, _, _, a := c.RGBA()
				if a > 0 {
					canvas.Set(x, y, c)
				}
			}
		}
		// рендерим канву в строки
		art.frames[idx] = renderPixels(canvas, srcW, srcH, dstW, dstH)
	}
	return art
}

// renderPixels преобразует пиксели в строки half-blocks с ANSI truecolor.
func renderPixels(canvas *image.RGBA, srcW, srcH, dstW, dstH int) []string {
	lines := make([]string, 0, (dstH+1)/2)
	for y := 0; y < dstH; y += 2 {
		var line strings.Builder
		for x := 0; x < dstW; x++ {
			sx := x * srcW / dstW
			sy1 := y * srcH / dstH
			sy2 := (y + 1) * srcH / dstH
			c1 := canvas.RGBAAt(sx, clamp(sy1, srcH))
			c2 := canvas.RGBAAt(sx, clamp(sy2, srcH))
			if c1.A == 0 && c2.A == 0 {
				line.WriteString(" ")
			} else if c2.A == 0 {
				fmt.Fprintf(&line, "\033[38;2;%d;%d;%dm▀", c1.R, c1.G, c1.B)
			} else if c1.A == 0 {
				fmt.Fprintf(&line, "\033[38;2;%d;%d;%dm▄", c2.R, c2.G, c2.B)
			} else {
				fmt.Fprintf(&line, "\033[38;2;%d;%d;%dm\033[48;2;%d;%d;%dm▀",
					c1.R, c1.G, c1.B, c2.R, c2.G, c2.B)
			}
		}
		line.WriteString("\033[0m")
		lines = append(lines, line.String())
	}
	return lines
}

func clamp(v, max int) int {
	if v >= max {
		return max - 1
	}
	if v < 0 {
		return 0
	}
	return v
}

// frame возвращает кадр по индексу, циклично — без финального кадра.
func (a *gifArt) frame(n int) []string {
	if a == nil || a.nframes == 0 {
		return nil
	}
	return a.frames[n%a.nframes]
}

// ============================ движок решений (RLHF) =======================
//
// Фаза 1 (name-based, во время прогрева): запоминает решения пользователя
// по имени процесса. "y" → auto-kill, "e" → auto-skip. Постоянно в decisions.json.
//
// Фаза 2 (k-NN классификатор, после прогрева + 20 решений): когда накоплено
// достаточно данных, классифицирует новые процессы по признакам (cpu, рост RSS,
// потоки...) методом k ближайших соседей. Если 4/5 соседей "kill" → авто-kill,
// если 4/5 "skip" → авто-skip, иначе спрашивает пользователя.

type decisionRecord struct {
	Name     string    `json:"name"`
	Features []float32 `json:"features"`
	Action   string    `json:"action"` // "kill" или "skip"
}

type decisionEngine struct {
	mu       sync.Mutex
	path     string
	AutoKill map[string]struct{} `json:"auto_kill"`
	AutoSkip map[string]struct{} `json:"auto_skip"`
	History  []decisionRecord    `json:"history"`
}

const decisionThreshold = 10 // сколько решений нужно для фазы 2

func newDecisionEngine(dir string) *decisionEngine {
	d := &decisionEngine{
		path:     filepath.Join(dir, "decisions.json"),
		AutoKill: make(map[string]struct{}),
		AutoSkip: make(map[string]struct{}),
	}
	d.load()
	return d
}

func (d *decisionEngine) load() {
	data, err := os.ReadFile(d.path)
	if err != nil {
		return
	}
	var raw struct {
		AutoKill map[string]struct{} `json:"auto_kill"`
		AutoSkip map[string]struct{} `json:"auto_skip"`
		History  []decisionRecord    `json:"history"`
	}
	if json.Unmarshal(data, &raw) == nil {
		d.AutoKill = raw.AutoKill
		d.AutoSkip = raw.AutoSkip
		d.History = raw.History
		if d.AutoKill == nil {
			d.AutoKill = make(map[string]struct{})
		}
		if d.AutoSkip == nil {
			d.AutoSkip = make(map[string]struct{})
		}
	}
}

func (d *decisionEngine) save() {
	d.mu.Lock()
	defer d.mu.Unlock()
	data, _ := json.MarshalIndent(struct {
		AutoKill map[string]struct{} `json:"auto_kill"`
		AutoSkip map[string]struct{} `json:"auto_skip"`
		History  []decisionRecord    `json:"history"`
	}{d.AutoKill, d.AutoSkip, d.History}, "", "  ")
	_ = os.WriteFile(d.path, data, 0644)
}

// record сохраняет решение пользователя и обновляет списки.
func (d *decisionEngine) record(name string, features []float32, action string) {
	d.mu.Lock()
	fc := make([]float32, len(features))
	copy(fc, features)
	d.History = append(d.History, decisionRecord{Name: name, Features: fc, Action: action})
	if len(d.History) > 500 {
		d.History = d.History[len(d.History)-500:]
	}
	if action == "kill" {
		d.AutoKill[name] = struct{}{}
	} else if action == "skip" {
		d.AutoSkip[name] = struct{}{}
	}
	d.mu.Unlock()
	d.save() // сохранение ВНЕ мьютекса — иначе дедлок с save()
}

// decide проверяет, можно ли решить автоматически без вопроса.
// Возвращает (action, confidence, source). action="" если нужно спросить.
//
// Приоритет:
// 1. k-NN (если фаза 2 активна) — решает по ПРИЗНАКАМ, не по имени
// 2. Name-based (fallback) — если k-NN не уверен, проверяет по имени
// 3. Спросить пользователя
func (d *decisionEngine) decide(name string, features []float32, warmupDone bool) (action string, conf float64, source string) {
	d.mu.Lock()
	defer d.mu.Unlock()

	// Фаза 2: k-NN — ПЕРВЫЙ приоритет (по признакам, не по имени)
	if warmupDone && len(d.History) >= decisionThreshold {
		a, c, s := d.knn(features)
		if a != "" {
			return a, c, s // k-NN уверен — решение по признакам
		}
		// k-NN не уверен — fall through к name-based
	}

	// Фаза 1: name-based — fallback когда k-NN не уверен или не активен
	if _, ok := d.AutoSkip[name]; ok {
		return "skip", 1.0, "name"
	}
	if _, ok := d.AutoKill[name]; ok {
		return "kill", 1.0, "name"
	}

	return "", 0, ""
}

// knn — классификатор k ближайших соседей по 8 признакам.
func (d *decisionEngine) knn(features []float32) (action string, conf float64, source string) {
	type neighbor struct {
		idx  int
		dist float64
	}
	nb := make([]neighbor, len(d.History))
	for i, rec := range d.History {
		var sum float64
		for j := range features {
			diff := float64(features[j] - rec.Features[j])
			sum += diff * diff
		}
		nb[i] = neighbor{i, math.Sqrt(sum)}
	}
	sort.Slice(nb, func(i, j int) bool { return nb[i].dist < nb[j].dist })

	k := 5
	if k > len(nb) {
		k = len(nb)
	}
	kills := 0
	for i := 0; i < k; i++ {
		if d.History[nb[i].idx].Action == "kill" {
			kills++
		}
	}
	conf = float64(kills) / float64(k)
	if kills >= 4 {
		return "kill", conf, "ml"
	}
	if kills <= 1 {
		return "skip", conf, "ml"
	}
	return "", 0.5, "" // неуверенно — спросить
}

// progress — прогресс обучения (0..1) для второго бара.
func (d *decisionEngine) progress() float64 {
	d.mu.Lock()
	defer d.mu.Unlock()
	p := float64(len(d.History)) / float64(decisionThreshold)
	if p > 1 {
		p = 1
	}
	return p
}

// phase2ready — фаза 2 активна?
func (d *decisionEngine) phase2ready(warmupDone bool) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return warmupDone && len(d.History) >= decisionThreshold
}

// ============================ TUI: ниндзя + логи ============================
//
// Полноэкранный TUI с двумя панелями:
//   ┌──────────────────┬─────────────────────────────┐
//   │  ЗАЩИТНИК         │ ─ ЛОГИ ─────────────────── │
//   │                  │                             │
//   │      ╲           │ VERDICT WARN pid=...        │
//   │     🥷═o         │ KILLED pid=... tree=...     │
//   │     ╱│╲          │ [warmup] горящие веса...    │
//   │     ╱ ╲          │ ...                         │
//   │                  │                             │
//   │  [████████░░]    │                             │
//   │  ПРОГРЕВ 2.0/3ч  │                             │
//   │  thr=2.50        │                             │
//   │                  │ > УБИТЬ? [y/N/e] _          │
//   └──────────────────┴─────────────────────────────┘
//
// Во время прогрева ниндзя показывает бурную деятельность: меч крутится,
// фигура эластично прыгает (синусоида), частицы летают. После прогрева —
// статичная стойка защиты (меч в вертикальной гвардии).

// logRing — кольцевой буфер логов для правой панели TUI.
type logRing struct {
	mu    sync.Mutex
	lines []string
	cap   int
}

var ring = &logRing{cap: 200}

func (r *logRing) add(s string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.lines) >= r.cap {
		r.lines = r.lines[1:]
	}
	r.lines = append(r.lines, s)
}

func (r *logRing) snapshot(n int) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	start := len(r.lines) - n
	if start < 0 {
		start = 0
	}
	out := make([]string, len(r.lines)-start)
	copy(out, r.lines[start:])
	return out
}

type banner struct {
	mu         sync.Mutex
	enabled    bool
	paused     bool
	firstDrawn bool
	frame      int
	threshold  float32
	procs      int
	verdicts   int
	killed     int
	excluded   int
	warmup     *warmup
	dec        *decisionEngine
	promptText string
	gifWarmup  *gifArt
	gifActive  *gifArt
	inlineMode bool
	imgShown   string
}

var nb = &banner{}

// (ниндзя убран — вместо него случайные узоры в drawPattern)

func (b *banner) start(thr float32) {
	if !useColor || !b.enabled {
		return
	}
	b.threshold = thr
	rows, cols := termSize()
	if rows < 10 || cols < 50 {
		b.enabled = false
		return
	}
	// скрыть курсор, очистить экран
	fmt.Fprint(os.Stderr, "\033[?25l\033[2J")
	b.redraw()
	go b.loop()
}

func (b *banner) stop() {
	if !b.enabled {
		return
	}
	fmt.Fprint(os.Stderr, "\033[?25h\033[2J\033[H") // показать курсор, очистить
}

func (b *banner) loop() {
	t := time.NewTicker(150 * time.Millisecond) // плавная анимация
	defer t.Stop()
	for range t.C {
		b.mu.Lock()
		if b.paused {
			b.mu.Unlock()
			continue // prompt активен — не перерисовываем, ввод виден
		}
		b.frame++
		b.mu.Unlock()
		b.redraw()
	}
}

func (b *banner) setPrompt(text string) {
	b.mu.Lock()
	b.promptText = text
	b.paused = true // заморозка: терминал эхоит ввод пользователя
	b.mu.Unlock()
	b.redraw() // финальная отрисовка с prompt
}

func (b *banner) clearPrompt() {
	b.mu.Lock()
	b.promptText = ""
	b.paused = false // разморозка
	b.mu.Unlock()
	b.redraw()
}

// drawAt — позиционирует курсор и пишет текст.
func drawAt(row, col int, text string) {
	fmt.Fprintf(os.Stderr, "\033[%d;%dH%s", row, col, text)
}

// redraw перерисовывает экран. В inline mode (iTerm2) — без \033[2J,
// GIF отправляется один раз и анимируется терминалом нативно.
func (b *banner) redraw() {
	if !b.enabled {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	rows, cols := termSize()

	// Первый кадр — полная очистка, потом только построчное \033[K
	if !b.firstDrawn {
		fmt.Fprint(os.Stderr, "\033[2J\033[H")
		b.firstDrawn = true
	}

	warmupActive := b.warmup != nil && !b.warmup.isComplete()

	// === ВЕРХ: бары (строки 1-6, фиксированы) ===
	drawAt(1, 1, "\033[K"+paint(cBold+cCrit, "ЗАЩИТНИК"))
	b.drawBar(2, warmupActive)
	drawAt(7, 1, "\033[K"+paint(cInfo, strings.Repeat("─", min(cols, 60))))

	// === НИЗ: логи (строки 8 до rows-1) ===
	logs := ring.snapshot(rows - 9)
	for i, line := range logs {
		drawAt(8+i, 1, "\033[K"+truncateVis(line, min(cols, 120)))
	}

	// === Prompt / статус (последняя строка) ===
	if b.promptText != "" {
		drawAt(rows, 1, "\033[K"+paint(cCrit, b.promptText)+" ")
		// курсор уже после текста + пробел — пользователь печатает тут
	} else {
		drawAt(rows, 1, "\033[K"+paint(cInfo,
			fmt.Sprintf("%s │ Ctrl+C — выход", time.Now().Format("15:04:05"))))
	}
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// drawBar — три прогресс-бара + статистика (вертикальный layout).
func (b *banner) drawBar(barRow int, warmupActive bool) {
	const barW = 12

	// Бар 1: прогрев весов
	if warmupActive {
		p := b.warmup.progress()
		pct := int(p * 100)
		studyMin := b.warmup.state.StudySeconds / 60.0
		targetMin := b.warmup.target.Minutes()
		timeStr := fmt.Sprintf("%.0fм", studyMin)
		if studyMin >= 60 {
			timeStr = fmt.Sprintf("%.1fч", b.warmup.state.HoursStudied)
		}
		targetStr := fmt.Sprintf("%.0fм", targetMin)
		if targetMin >= 60 {
			targetStr = fmt.Sprintf("%.1fч", b.warmup.target.Hours())
		}
		drawAt(barRow, 1, "\033[K"+fmt.Sprintf("%s %s %d%% %s/%s",
			paint(cWarn, "ВЕСА   "), progressBar(p, barW), pct, timeStr, targetStr))
	} else {
		drawAt(barRow, 1, "\033[K"+fmt.Sprintf("%s %s 100%%",
			paint(cKill, "ВЕСА   "), paint(cKill, progressBar(1.0, barW))))
	}

	// Бар 2: обучение решений
	if b.dec != nil {
		dp := b.dec.progress()
		dpct := int(dp * 100)
		warmupDone := b.warmup == nil || b.warmup.isComplete()
		p2ready := b.dec.phase2ready(warmupDone)
		drawAt(barRow+1, 1, "\033[K"+fmt.Sprintf("%s %s %d%% %d/%d",
			paint(cWarn, "РЕШЕНИЯ"), progressBar(dp, barW), dpct, len(b.dec.History), decisionThreshold))

		// Бар 3: ML-AUTO
		if p2ready {
			drawAt(barRow+2, 1, "\033[K"+fmt.Sprintf("%s %s АКТИВЕН",
				paint(cKill, "ML-AUTO"), paint(cKill, progressBar(1.0, barW))))
		} else if !warmupDone {
			drawAt(barRow+2, 1, "\033[K"+fmt.Sprintf("%s %s ждёт веса",
				paint(cInfo, "ML-AUTO"), paint(cInfo, progressBar(0, barW))))
		} else {
			drawAt(barRow+2, 1, "\033[K"+fmt.Sprintf("%s %s ждёт решения %d/%d",
				paint(cInfo, "ML-AUTO"), paint(cInfo, progressBar(0, barW)), len(b.dec.History), decisionThreshold))
		}
	}

	drawAt(barRow+3, 1, "\033[K"+paint(cInfo,
		fmt.Sprintf("thr=%.2f  procs=%d  verdicts=%d  killed=%d  excl=%d",
			b.threshold, b.procs, b.verdicts, b.killed, b.excluded)))
}

// progressBar рисует [████████░░░░].
func progressBar(p float64, width int) string {
	filled := int(p * float64(width))
	if filled > width {
		filled = width
	}
	if filled < 0 {
		filled = 0
	}
	bar := ""
	for i := 0; i < width; i++ {
		if i < filled {
			bar += "█"
		} else {
			bar += "░"
		}
	}
	return "[" + bar + "]"
}

// truncateVis обрезает строку по видимым символам, сохраняя ANSI-коды.
func truncateVis(s string, maxVis int) string {
	var out strings.Builder
	vis := 0
	i := 0
	for i < len(s) && vis < maxVis {
		if s[i] == '\033' && i+1 < len(s) && s[i+1] == '[' {
			j := i + 2
			for j < len(s) && s[j] != 'm' {
				j++
			}
			if j < len(s) {
				j++
			}
			out.WriteString(s[i:j])
			i = j
		} else {
			out.WriteByte(s[i])
			vis++
			i++
		}
	}
	if vis >= maxVis {
		out.WriteString("…")
	}
	return out.String()
}

// visLen возвращает видимую длину строки (без ANSI-кодов).
func visLen(s string) int {
	n := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '\033' && i+1 < len(s) && s[i+1] == '[' {
			i++
			for i < len(s) && s[i] != 'm' {
				i++
			}
		} else {
			n++
		}
	}
	return n
}

func (b *banner) setProcs(n int)    { b.mu.Lock(); b.procs = n; b.mu.Unlock() }
func (b *banner) addVerdict()       { b.mu.Lock(); b.verdicts++; b.mu.Unlock() }
func (b *banner) addKilled(n int)   { b.mu.Lock(); b.killed += n; b.mu.Unlock() }
func (b *banner) setExcluded(n int) { b.mu.Lock(); b.excluded = n; b.mu.Unlock() }

// logWriter перехватывает log.Printf в кольцевой буфер для TUI.
type logWriter struct{}

func (lw logWriter) Write(p []byte) (int, error) {
	s := strings.TrimRight(string(p), "\n")
	for _, line := range strings.Split(s, "\n") {
		if line != "" {
			ring.add(line)
		}
	}
	return len(p), nil
}

// termSize возвращает размеры терминала через ioctl(TIOCGWINSZ).
func termSize() (rows, cols int) {
	var ws struct{ row, col, x, y uint16 }
	ioctl := uintptr(0x40087468) // TIOCGWINSZ darwin
	if runtime.GOOS == "linux" {
		ioctl = 0x5413
	}
	_, _, err := syscall.Syscall(syscall.SYS_IOCTL, os.Stderr.Fd(), ioctl, uintptr(unsafe.Pointer(&ws)))
	if err != 0 || ws.row == 0 {
		return 24, 80
	}
	return int(ws.row), int(ws.col)
}

// ============================ горячие веса (online-обучение) ==============
//
// Страж не просто использует статичные синтетические веса — он дообучается
// на реальных процессах конкретной машины. Фазы:
//   1. ПРОГРЕВ: собирает нормальные образцы, каждые 10 мин дообучает веса,
//      сохраняет прогресс. При рестарте продолжает с накопленного.
//   2. АКТИВЕН: после targetHours (3-5ч) веса стабильны, прогрев завершён.
// Веса сохраняются в ~/.config/aiprocguard/weights/<host>_<дата>.json.

const (
	warmupRetrainInterval = 10 * time.Minute // частота дообучения
	warmupSaveInterval    = 60 * time.Second // частота сохранения состояния
	warmupBufferCap       = 20000            // максимум образцов в буфере
	warmupCollectPerTick  = 30               // сколько процессов собрать за тик
)

// ----------------------- тренер (backprop + Adam на Go) --------------------

type trainer struct {
	layers []layer
	mw, vw [][][]float32 // Adam-моменты весов [layer][in][out]
	mb, vb [][]float32   // Adam-моменты смещений [layer][out]
	t      int
	lr     float32
	b1, b2 float32
	eps    float32
}

func newTrainer(base *model, lr float32) *trainer {
	tr := &trainer{lr: lr, b1: 0.9, b2: 0.999, eps: 1e-8}
	tr.layers = make([]layer, len(base.Layers))
	for li, bl := range base.Layers {
		w := make([][]float32, len(bl.W))
		for i := range bl.W {
			w[i] = make([]float32, len(bl.W[i]))
			copy(w[i], bl.W[i])
		}
		b := make([]float32, len(bl.B))
		copy(b, bl.B)
		tr.layers[li] = layer{W: w, B: b}
		mw := make([][]float32, len(bl.W))
		vw := make([][]float32, len(bl.W))
		for i := range bl.W {
			mw[i] = make([]float32, len(bl.W[i]))
			vw[i] = make([]float32, len(bl.W[i]))
		}
		tr.mw = append(tr.mw, mw)
		tr.vw = append(tr.vw, vw)
		tr.mb = append(tr.mb, make([]float32, len(bl.B)))
		tr.vb = append(tr.vb, make([]float32, len(bl.B)))
	}
	return tr
}

func (tr *trainer) forwardActs(x []float32) [][]float32 {
	acts := [][]float32{x}
	a := x
	for li := range tr.layers {
		lr := tr.layers[li]
		z := make([]float32, len(lr.B))
		for j := range lr.B {
			s := lr.B[j]
			for i := range a {
				s += a[i] * lr.W[i][j]
			}
			z[j] = s
		}
		out := make([]float32, len(z))
		if li < len(tr.layers)-1 {
			for j := range z {
				if z[j] > 0 {
					out[j] = z[j]
				}
			}
		} else {
			for j := range z {
				out[j] = float32(math.Tanh(float64(z[j])))
			}
		}
		acts = append(acts, out)
		a = out
	}
	return acts
}

// trainBatch — один шаг Adam по мини-батчу нормализованных векторов.
func (tr *trainer) trainBatch(batch [][]float32) float32 {
	n := len(batch)
	gW := make([][][]float32, len(tr.layers))
	gB := make([][]float32, len(tr.layers))
	for li := range tr.layers {
		gW[li] = make([][]float32, len(tr.layers[li].W))
		for i := range gW[li] {
			gW[li][i] = make([]float32, len(tr.layers[li].W[i]))
		}
		gB[li] = make([]float32, len(tr.layers[li].B))
	}

	var loss float32
	for _, x := range batch {
		acts := tr.forwardActs(x)
		recon := acts[len(acts)-1]
		grad := make([]float32, len(recon))
		for j := range recon {
			d := recon[j] - x[j]
			loss += d * d
			grad[j] = (2.0 / float32(n)) * d * (1 - recon[j]*recon[j])
		}
		for li := len(tr.layers) - 1; li >= 0; li-- {
			aPrev := acts[li]
			for j := range tr.layers[li].B {
				gB[li][j] += grad[j]
				for i := range aPrev {
					gW[li][i][j] += aPrev[i] * grad[j]
				}
			}
			if li > 0 {
				newGrad := make([]float32, len(aPrev))
				for i := range aPrev {
					if aPrev[i] > 0 {
						s := float32(0)
						for j := range tr.layers[li].B {
							s += grad[j] * tr.layers[li].W[i][j]
						}
						newGrad[i] = s
					}
				}
				grad = newGrad
			}
		}
	}

	tr.t++
	bc1 := 1 - float32(math.Pow(float64(tr.b1), float64(tr.t)))
	bc2 := 1 - float32(math.Pow(float64(tr.b2), float64(tr.t)))
	for li := range tr.layers {
		for i := range tr.layers[li].W {
			for j := range tr.layers[li].W[i] {
				g := gW[li][i][j]
				tr.mw[li][i][j] = tr.b1*tr.mw[li][i][j] + (1-tr.b1)*g
				tr.vw[li][i][j] = tr.b2*tr.vw[li][i][j] + (1-tr.b2)*g*g
				mhat := tr.mw[li][i][j] / bc1
				vhat := tr.vw[li][i][j] / bc2
				tr.layers[li].W[i][j] -= tr.lr * mhat / (float32(math.Sqrt(float64(vhat))) + tr.eps)
			}
		}
		for j := range tr.layers[li].B {
			g := gB[li][j]
			tr.mb[li][j] = tr.b1*tr.mb[li][j] + (1-tr.b1)*g
			tr.vb[li][j] = tr.b2*tr.vb[li][j] + (1-tr.b2)*g*g
			mhat := tr.mb[li][j] / bc1
			vhat := tr.vb[li][j] / bc2
			tr.layers[li].B[j] -= tr.lr * mhat / (float32(math.Sqrt(float64(vhat))) + tr.eps)
		}
	}
	return loss / float32(n)
}

// train запускает epochs эпох по батчам, перетасовывая данные.
func (tr *trainer) train(data [][]float32, epochs, batchSize int) {
	rng := simpleRng{state: uint64(time.Now().UnixNano())}
	for ep := 0; ep < epochs; ep++ {
		rng.shuffle(data)
		for i := 0; i < len(data); i += batchSize {
			end := i + batchSize
			if end > len(data) {
				end = len(data)
			}
			tr.trainBatch(data[i:end])
		}
	}
}

// toModel собирает новую модель из обученных слоёв (mean/std/threshold от базы).
func (tr *trainer) toModel(base *model) *model {
	m := *base
	layers := make([]layer, len(tr.layers))
	for li, tl := range tr.layers {
		w := make([][]float32, len(tl.W))
		for i := range tl.W {
			w[i] = make([]float32, len(tl.W[i]))
			copy(w[i], tl.W[i])
		}
		b := make([]float32, len(tl.B))
		copy(b, tl.B)
		layers[li] = layer{W: w, B: b}
	}
	m.Layers = layers
	return &m
}

// simpleRng — мини-ГПСЧ для перетасовки ( xorshift64).
type simpleRng struct{ state uint64 }

func (r *simpleRng) next() uint64 {
	r.state ^= r.state << 13
	r.state ^= r.state >> 7
	r.state ^= r.state << 17
	return r.state
}

func (r *simpleRng) shuffle(data [][]float32) {
	for i := len(data) - 1; i > 0; i-- {
		j := int(r.next() % uint64(i+1))
		data[i], data[j] = data[j], data[i]
	}
}

// ----------------------- буфер признаков ----------------------------------

type featureBuffer struct {
	mu   sync.Mutex
	data [][]float32 // кольцевой буфер нормализованных [8]-векторов
	cap  int
}

func newFeatureBuffer(cap int) *featureBuffer {
	return &featureBuffer{data: make([][]float32, 0, cap), cap: cap}
}

func (fb *featureBuffer) add(v []float32) {
	fb.mu.Lock()
	defer fb.mu.Unlock()
	if len(fb.data) >= fb.cap {
		fb.data = fb.data[1:] // выталкиваем старейший (ring)
	}
	cp := make([]float32, len(v))
	copy(cp, v)
	fb.data = append(fb.data, cp)
}

func (fb *featureBuffer) snapshot() [][]float32 {
	fb.mu.Lock()
	defer fb.mu.Unlock()
	out := make([][]float32, len(fb.data))
	for i, v := range fb.data {
		cp := make([]float32, len(v))
		copy(cp, v)
		out[i] = cp
	}
	return out
}

func (fb *featureBuffer) len() int { fb.mu.Lock(); defer fb.mu.Unlock(); return len(fb.data) }

// save/load: компактный бинарный формат (count + count×8 float32).
func (fb *featureBuffer) save(path string) error {
	fb.mu.Lock()
	defer fb.mu.Unlock()
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	count := len(fb.data)
	if err := binary.Write(f, binary.LittleEndian, uint32(count)); err != nil {
		return err
	}
	for _, v := range fb.data {
		if err := binary.Write(f, binary.LittleEndian, v); err != nil {
			return err
		}
	}
	return nil
}

func (fb *featureBuffer) load(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var count uint32
	if err := binary.Read(f, binary.LittleEndian, &count); err != nil {
		return err
	}
	fb.data = fb.data[:0]
	for i := uint32(0); i < count; i++ {
		v := make([]float32, 8)
		if err := binary.Read(f, binary.LittleEndian, v); err != nil {
			return err
		}
		fb.data = append(fb.data, v)
	}
	return nil
}

// ----------------------- менеджер прогрева --------------------------------

type warmupState struct {
	Hostname       string  `json:"hostname"`
	StudySeconds   float64 `json:"study_seconds"`
	TargetSeconds  float64 `json:"target_seconds"`
	WarmupComplete bool    `json:"warmup_complete"`
	LastWeights    string  `json:"last_weights"`
	HoursStudied   float64 `json:"hours_studied"` // подсказка-число: сколько часов собрано
}

type warmup struct {
	dir         string // ~/.config/aiprocguard
	statePath   string
	bufferPath  string
	weightsDir  string
	hostname    string
	target      time.Duration
	buf         *featureBuffer
	eng         *engine
	mu          sync.Mutex
	state       warmupState
	lastRetrain time.Time
	lastSave    time.Time
}

func newWarmup(eng *engine, targetHours float64) *warmup {
	dir := configDir()
	w := &warmup{
		dir:        dir,
		statePath:  filepath.Join(dir, "warmup.json"),
		bufferPath: filepath.Join(dir, "buffer.bin"),
		weightsDir: filepath.Join(dir, "weights"),
		hostname:   hostname(),
		target:     time.Duration(targetHours * float64(time.Hour)),
		buf:        newFeatureBuffer(warmupBufferCap),
		eng:        eng,
	}
	w.state.TargetSeconds = w.target.Seconds()
	w.state.Hostname = w.hostname
	w.load()
	return w
}

func (w *warmup) load() {
	if data, err := os.ReadFile(w.statePath); err == nil {
		json.Unmarshal(data, &w.state)
	}
	// Если target изменился (другой --warmup-hours) — сброс прогрева
	if w.state.TargetSeconds > 0 && abs64(w.state.TargetSeconds-w.target.Seconds()) > 1.0 {
		w.state = warmupState{
			Hostname:      w.hostname,
			TargetSeconds: w.target.Seconds(),
		}
	}
	_ = w.buf.load(w.bufferPath)
}

func abs64(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

func (w *warmup) save() {
	w.state.HoursStudied = w.state.StudySeconds / 3600.0
	data, _ := json.MarshalIndent(w.state, "", "  ")
	_ = os.WriteFile(w.statePath, data, 0644)
	_ = w.buf.save(w.bufferPath)
}

// collect отбирает нормальные образцы из снимка и добавляет в буфер.
func (w *warmup) collect(samples []sample, dt time.Duration) {
	m := w.eng.model.Load()
	if m == nil {
		return
	}
	// берём до warmupCollectPerTick процессов, которые не выглядят аномалией
	collected := 0
	for _, s := range samples {
		if collected >= warmupCollectPerTick {
			break
		}
		// эвристический фильтр нормы: низкий cpu, нет роста, не аномалия моделью
		if s.CPUPct > 70 || s.RSSGrowthBps > 30*1024*1024 {
			continue
		}
		if anom, _ := m.isAnomaly(s.Features); anom {
			continue
		}
		// нормализуем и сохраняем
		norm := m.normalise(s.Features)
		w.buf.add(norm)
		collected++
	}
	w.state.StudySeconds += dt.Seconds()
}

// retrain дообучает веса на собранном буфере и горячо подменяет модель.
func (w *warmup) retrain() {
	snap := w.buf.snapshot()
	if len(snap) < 200 {
		return // слишком мало данных
	}
	base := w.eng.model.Load()
	// fine-tune: низкий lr чтобы не забыть синтетический базис
	tr := newTrainer(base, 5e-4)
	epochs := 50
	if len(snap) > 5000 {
		epochs = 30
	}
	batch := 256
	if len(snap) < batch {
		batch = len(snap)
	}
	tr.train(snap, epochs, batch)
	newM := tr.toModel(base)
	// пересчёт порога по новому буферу
	w.recomputeThreshold(newM, snap)
	w.eng.swapModel(newM)

	// сохраняем веса в файл <host>_<дата>.json
	_ = os.MkdirAll(w.weightsDir, 0755)
	// Один файл горячих весов — перезаписывается при каждом дообучении.
	// Накопление обучения идёт в самих весах (fine-tune от предыдущих),
	// не в количестве файлов.
	fname := filepath.Join(w.weightsDir, w.hostname+"_hot.json")
	w.saveWeightsToFile(newM, fname)
	w.state.LastWeights = fname

	log.Printf("%s горящие веса обновлены: %s (буфер=%d, study=%.1fч)",
		paint(cInfo, "[warmup]"), filepath.Base(fname), len(snap), w.state.HoursStudied)
}

// recomputeThreshold — НЕ пересчитываем порог во время прогрева.
// Исходный порог (2.4975) выбран F1-оптимизацией + правилом 6σ.
// Дообучение улучшает реконструкцию нормы, но порог остаётся фиксированным —
// иначе дрейф вверх гасит детекцию реальных аномалий.
func (w *warmup) recomputeThreshold(m *model, data [][]float32) {
	// порог не меняем — сохраняем исходный
}

func (w *warmup) saveWeightsToFile(m *model, path string) {
	spec := map[string]interface{}{
		"layout": m.Layout, "activation": m.Activation,
		"output_activation": m.OutputActivation, "feature_names": m.FeatureNames,
		"mean": m.Mean, "std": m.Std, "threshold": m.Threshold,
		"layers":  m.Layers,
		"metrics": map[string]interface{}{"source": "hot_retrain", "hostname": w.hostname},
	}
	data, _ := json.Marshal(spec)
	_ = os.WriteFile(path, data, 0644)
}

// isComplete — прогрев завершён?
func (w *warmup) isComplete() bool {
	return w.state.StudySeconds >= w.target.Seconds() || w.state.WarmupComplete
}

// progress для баннера: 0..1
func (w *warmup) progress() float64 {
	p := w.state.StudySeconds / w.target.Seconds()
	if p > 1 {
		p = 1
	}
	return p
}

// tick вызывается каждый проход демона.
// Во время прогрева: собираем данные + дообучаем каждые 10 мин.
// Порог НЕ пересчитываем (фиксированный).
func (w *warmup) tick(samples []sample, dt time.Duration, now time.Time) {
	if w.isComplete() {
		return
	}
	w.collect(samples, dt)
	if now.Sub(w.lastRetrain) >= warmupRetrainInterval && w.buf.len() >= 200 {
		w.retrain()
		w.lastRetrain = now
	}
	if now.Sub(w.lastSave) >= warmupSaveInterval {
		w.save()
		w.lastSave = now
	}
	if w.isComplete() && !w.state.WarmupComplete {
		w.state.WarmupComplete = true
		w.retrain()
		w.save()
		log.Printf("%s прогрев завершён (%.1fч) — веса обучены на %d образцах",
			paint(cKill, "[warmup]"), w.state.HoursStudied, w.buf.len())
	}
}

// configDir возвращает путь к папке запуска агента — веса, буфер и состояние
// прогрева сохраняются рядом с бинарником, а не в ~/.config.
func configDir() string {
	wd, err := os.Getwd()
	if err != nil {
		return "."
	}
	return wd
}

func hostname() string {
	if h, err := os.Hostname(); err == nil {
		// sanitize: убираем точки/пробелы
		return strings.NewReplacer(".", "-", " ", "-", ":", "-").Replace(h)
	}
	return "unknown"
}

// ============================ демон ========================================

type flags struct {
	weightsPath  string
	interval     time.Duration
	grace        time.Duration
	dryRun       bool
	autoKill     bool
	once         bool
	quiet        bool
	cpuSustained float64
	memBloatFrac float64
	confirm      int
	whitelistSub string
	noNinja      bool
	noWarmup     bool
	noInteract   bool
	warmupHours  float64
	gifWarmup    string
	gifActive    string
}

func main() {
	var f flags
	flag.StringVar(&f.weightsPath, "weights", "", "путь к weights.json (переопределяет встроенный)")
	flag.DurationVar(&f.interval, "interval", 2*time.Second, "интервал опроса")
	flag.DurationVar(&f.grace, "grace", 3*time.Second, "окно SIGTERM→SIGKILL")
	flag.BoolVar(&f.dryRun, "dry-run", false, "детект+лог, без kill и без prompt")
	flag.BoolVar(&f.autoKill, "auto-kill", false, "kill автоматически без prompt (для серверов)")
	flag.BoolVar(&f.once, "once", false, "один проход и выход")
	flag.BoolVar(&f.quiet, "quiet", false, "подавить по-отсчётные логи")
	flag.Float64Var(&f.cpuSustained, "cpu-sustained-pct", 95.0, "порог cpu% для sustained-hog")
	flag.Float64Var(&f.memBloatFrac, "mem-bloat-frac", 0.55, "доля RSS/RAM для bloat")
	flag.IntVar(&f.confirm, "confirm-samples", 2, "подряд аномальных отсчётов до вердикта")
	flag.StringVar(&f.whitelistSub, "whitelist-sub", "", "доп. безопасные подстроки имён (через запятую)")
	flag.BoolVar(&f.noNinja, "no-ninja", false, "отключить ниндзя-баннер")
	flag.BoolVar(&f.noWarmup, "no-warmup", false, "отключить прогрев (горячие веса)")
	flag.BoolVar(&f.noInteract, "no-interact", false, "без интерактива — только логи + бар (без kill/prompt)")
	flag.Float64Var(&f.warmupHours, "warmup-hours", 3.0, "часов сбора данных до завершения прогрева")
	flag.StringVar(&f.gifWarmup, "gif-warmup", "warmup.gif", "GIF во время прогрева")
	flag.StringVar(&f.gifActive, "gif-active", "active.gif", "GIF после прогрева (активный режим)")
	flag.Parse()
	// --no-interact: промт через диалог рабочего стола (фоновый режим),
	// не через терминал. Агент всё равно спрашивает перед kill.
	if f.noInteract && !f.dryRun && !f.autoKill {
		// остаётся интерактивным, но prompt через GUI диалог
	}

	// Загрузка весов: если прогрев уже завершён — грузим горящие веса,
	// иначе — встроенные синтетические.
	weightsPath := f.weightsPath
	if weightsPath == "" && !f.noWarmup && !f.dryRun {
		statePath := filepath.Join(configDir(), "warmup.json")
		if data, err := os.ReadFile(statePath); err == nil {
			var st warmupState
			json.Unmarshal(data, &st)
			if st.WarmupComplete && st.LastWeights != "" {
				if _, err := os.Stat(st.LastWeights); err == nil {
					weightsPath = st.LastWeights
				}
			}
		}
	}
	m, err := loadModel(weightsPath)
	if err != nil {
		log.Fatalf("load model: %v", err)
	}
	if weightsPath != "" && weightsPath != f.weightsPath {
		log.Printf("%s загружены горящие веса: %s", paint(cKill, "[warmup]"), filepath.Base(weightsPath))
	}

	// Ниндзя-баннер настраивается после warmup (нужна ссылка на wm).

	log.Printf("%s", paint(cInfo, fmt.Sprintf("aiprocguard started: threshold=%.4f interval=%s dry-run=%v os=%s",
		m.Threshold, f.interval, f.dryRun, runtime.GOOS)))

	cfg := defaultConfig()
	cfg.cpuSustainedPct = f.cpuSustained
	cfg.memBloatFrac = f.memBloatFrac
	cfg.confirmSamples = f.confirm
	cfg.selfExempt = true
	for _, s := range splitCSV(f.whitelistSub) {
		cfg.whitelistSub = append(cfg.whitelistSub, s)
	}
	eng := newEngine(m, cfg)
	coll := newCollector()
	ntf := newRateLimitedNotifier(defaultNotifier(), 60*time.Second)
	ko := defaultKillOpts()
	ko.grace = f.grace
	var p *prompter

	// Горячие веса: прогрев на реальных данных системы.
	var wm *warmup
	if !f.dryRun && !f.noWarmup {
		wm = newWarmup(eng, f.warmupHours)
		if !wm.isComplete() {
			log.Printf("%s прогрев: %.1fч/%.1fч собрано, буфер=%d (продолжаем после рестарта)",
				paint(cWarn, "[warmup]"), wm.state.HoursStudied, wm.target.Hours(), wm.buf.len())
		} else {
			log.Printf("%s веса уже прогреты (%.1fч), последний файл: %s",
				paint(cKill, "[warmup]"), wm.state.HoursStudied, filepath.Base(wm.state.LastWeights))
		}
	}

	// Движок решений (RLHF) — фаза 1: name-based, фаза 2: k-NN классификатор
	dec := newDecisionEngine(configDir())
	log.Printf("%s решений в памяти: kill=%d skip=%d history=%d",
		paint(cInfo, "[decisions]"), len(dec.AutoKill), len(dec.AutoSkip), len(dec.History))

	if !f.dryRun && !f.autoKill {
		p = newPrompter(newStdinReader(), m.Threshold, f.noInteract, dec, func() bool {
			return wm != nil && wm.isComplete()
		})
		if f.noInteract {
			log.Printf("%s", paint(cInfo, "фоновый режим: промт через диалог рабочего стола (--no-interact)"))
		} else {
			log.Printf("%s", paint(cInfo, "интерактивный режим: страж спросит перед убийством (--auto-kill для авто)"))
		}
	} else if f.autoKill {
		log.Printf("%s", paint(cCrit, "ВНИМАНИЕ: авто-kill включён — критические процессы убиваются без спроса"))
	}

	// Ниндзя-баннер: фиксированная верхняя строка с крутящимся мечом.
	nb.enabled = useColor && !f.noNinja && !f.once
	nb.warmup = wm
	nb.dec = dec
	if nb.enabled {
		_, tc := termSize()
		gifW := tc/2 - 2
		if gifW < 28 {
			gifW = 28
		}
		gifH := 14
		nb.gifWarmup = loadGIF(f.gifWarmup, gifW, gifH)
		nb.gifActive = loadGIF(f.gifActive, gifW, gifH)
		// iTerm2 — нативное качество через inline image protocol.
		// В остальных терминалах блочный рендеринг GIF выглядит ужасно —
		// используем быстрый ASCII-ниндзя без лагов.
		nb.inlineMode = isITerm2() && (nb.gifWarmup != nil || nb.gifActive != nil)
		if nb.inlineMode {
			log.Printf("%s iTerm2 — GIF через inline image (нативное качество)", paint(cInfo, "[tui]"))
		} else if nb.gifWarmup != nil {
			log.Printf("%s GIF доступны только в iTerm2 — используется ASCII-ниндзя", paint(cInfo, "[tui]"))
			nb.gifWarmup = nil // отключаем блочный рендер, переходим на ASCII
			nb.gifActive = nil
		}
		log.SetOutput(logWriter{})
		nb.start(m.Threshold)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if _, err := coll.collect(); err != nil {
		log.Printf("warmup: %v", err)
	}
	runOnce(ctx, &f, eng, coll, ntf, p, wm, ko)
	if f.once {
		return
	}
	tick := time.NewTicker(f.interval)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			nb.stop()
			log.Printf("%s", paint(cInfo, "aiprocguard stopping"))
			if wm != nil {
				wm.save()
			}
			if p != nil {
				if ex := p.excludedNames(); len(ex) > 0 {
					log.Printf("исключены за сессию: %v", ex)
				}
			}
			return
		case <-tick.C:
			runOnce(ctx, &f, eng, coll, ntf, p, wm, ko)
		}
	}
}

func runOnce(ctx context.Context, f *flags, e *engine, c *collector, n *rateLimitedNotifier, p *prompter, wm *warmup, ko killOpts) {
	samples, err := c.collect()
	if err != nil {
		log.Printf("collect: %v", err)
		return
	}
	verdicts := e.detect(samples, time.Now())
	nb.setProcs(len(samples))
	nb.threshold = e.model.Load().Threshold
	if wm != nil {
		wm.tick(samples, f.interval, time.Now())
	}
	if len(verdicts) == 0 {
		return
	}
	now := time.Now()
	for _, v := range verdicts {
		v := v
		nb.addVerdict()
		// Все вердикты в лог (анализ). Десктоп-уведомление — только критика
		// с rate-limit, иначе всплески заливают рабочий стол.
		sevTag := paint(cWarn, "WARN")
		if v.severity == sevCritical {
			sevTag = paint(cCrit, "CRIT")
		}
		log.Printf("%s pid=%d name=%s user=%s cpu=%.1f%% mem=%.1f%% rss=%.1fMB score=%.4f thr=%.4f reasons=%v sev=%d",
			"VERDICT "+sevTag, v.PID, v.Name, v.Username, v.CPUPct, v.MemPct, v.RSSBytes/1e6,
			v.score, e.model.Load().Threshold, reasonsStr(v.reasons), v.severity)
		if v.severity == sevCritical && n.allow(v.PID, now) {
			title, body := formatAlert(v)
			if err := n.send(title, body); err != nil {
				log.Printf("notify: %v", err)
			}
		}
		if f.dryRun || !shouldKill(v) {
			continue
		}
		// Интерактив: спросить пользователя. auto-kill — без спроса.
		if !f.autoKill && p != nil {
			switch p.ask(v) {
			case actKill:
				// продолжить к ликвидации ниже
			default:
				continue
			}
		}
		// killTree в горутине — не блокирует главный цикл и TUI
		log.Printf("%s pid=%d name=%s...", paint(cCrit, "ликвидация"), v.PID, v.Name)
		go func(v verdict) {
			killed, err := killTree(int(v.PID), ko)
			if err != nil {
				log.Printf("%s", paint(cCrit, fmt.Sprintf("kill pid=%d name=%s: %v", v.PID, v.Name, err)))
				return
			}
			tag := "KILLED"
			if !f.autoKill {
				tag = "KILLED (user-confirmed)"
			}
			log.Printf("%s pid=%d name=%s tree=%v (%d procs)",
				paint(cKill, tag), v.PID, v.Name, killed, len(killed))
			nb.addKilled(len(killed))
			if p != nil {
				p.mu.Lock()
				for _, kpid := range killed {
					delete(p.state, int32(kpid))
				}
				p.mu.Unlock()
				nb.setExcluded(len(p.excludedNames()))
			}
		}(v)
	}
}

// shouldKill решает, давать ли команду на ликвидацию.
//
// Принцип: нейросеть НИКОГДА не убивает сама — она только оповещает.
// Ликвидация только по устойчивым rule-based сигналам, которые трудно
// спутать с нормальной работой:
//   - rZombie       — реап зомби безопасен (процесс уже мёртв)
//   - rCPUSustained — cpu ≥ 95% удержано ≥ 30с (сильный сигнал)
//   - rNeuralFlood  — нейро-аномалия И активный рост RSS > 50 МБ/с
//
// rNeuralCPU (нейро-спиннер без rule-based подтверждения) и rMemBloat
// (большой стабильный RSS) — только уведомление, без убийства.
func shouldKill(v verdict) bool {
	for _, r := range v.reasons {
		switch r {
		case rZombie:
			return true
		case rCPUSustained:
			return true
		case rNeuralFlood:
			if v.RSSGrowthBps > 50*1024*1024 {
				return true
			}
		}
	}
	return false
}

func formatAlert(v verdict) (title, body string) {
	title = "aiprocguard"
	if v.severity == sevCritical {
		title = "aiprocguard ⚠ critical"
	}
	body = fmt.Sprintf("%s (pid %d, user %s) — %s\ncpu=%.0f%% mem=%.0f%% rss=%.0fMB",
		v.Name, v.PID, v.Username, reasonsStr(v.reasons),
		v.CPUPct, v.MemPct, v.RSSBytes/1e6)
	return title, body
}

func reasonsStr(rs []reason) string {
	if len(rs) == 0 {
		return "none"
	}
	parts := make([]string, len(rs))
	for i, r := range rs {
		parts[i] = string(r)
	}
	return strings.Join(parts, ",")
}

func loadModel(path string) (*model, error) {
	if path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		return loadModelBytes(data)
	}
	return loadModelBytes(embeddedWeights)
}

func splitCSV(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}
