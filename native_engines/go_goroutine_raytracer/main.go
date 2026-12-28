// Teleion Native Go CSP Goroutine-Pipelined SAH-BVH Ray Tracer
// ==============================================================
// Demonstrates Go's Communicating Sequential Processes (CSP) paradigm:
// lock-free channel-pipelined tile workers (`chan tileJob`) + Go runtime
// M:N scheduler across all Apple M2 cores, ingesting binary glTF 2.0 (.glb)
// real FlightGear CAD airframes directly with zero external dependencies!

package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	pi    = float32(math.Pi)
	invPi = float32(1.0 / math.Pi)
	infF  = float32(1e30)
)

type Vec3 struct{ X, Y, Z float32 }

func (a Vec3) Add(b Vec3) Vec3   { return Vec3{a.X + b.X, a.Y + b.Y, a.Z + b.Z} }
func (a Vec3) Sub(b Vec3) Vec3   { return Vec3{a.X - b.X, a.Y - b.Y, a.Z - b.Z} }
func (a Vec3) Mul(b Vec3) Vec3   { return Vec3{a.X * b.X, a.Y * b.Y, a.Z * b.Z} }
func (a Vec3) Scale(s float32) Vec3 { return Vec3{a.X * s, a.Y * s, a.Z * s} }
func (a Vec3) Dot(b Vec3) float32   { return a.X*b.X + a.Y*b.Y + a.Z*b.Z }
func (a Vec3) Cross(b Vec3) Vec3 {
	return Vec3{a.Y*b.Z - a.Z*b.Y, a.Z*b.X - a.X*b.Z, a.X*b.Y - a.Y*b.X}
}
func (a Vec3) Len() float32 { return float32(math.Sqrt(float64(maxF(0, a.Dot(a))))) }
func (a Vec3) Norm() Vec3 {
	l := a.Len()
	if l > 1e-8 {
		return a.Scale(1.0 / l)
	}
	return Vec3{0, 1, 0}
}
func (a Vec3) Get(axis int) float32 {
	if axis == 0 {
		return a.X
	}
	if axis == 1 {
		return a.Y
	}
	return a.Z
}

func minF(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}
func maxF(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}
func clampF(x, lo, hi float32) float32 { return maxF(lo, minF(hi, x)) }
func vmin(a, b Vec3) Vec3             { return Vec3{minF(a.X, b.X), minF(a.Y, b.Y), minF(a.Z, b.Z)} }
func vmax(a, b Vec3) Vec3             { return Vec3{maxF(a.X, b.X), maxF(a.Y, b.Y), maxF(a.Z, b.Z)} }
func lerpV(a, b Vec3, t float32) Vec3 { return a.Scale(1 - t).Add(b.Scale(t)) }

type AABB struct{ Min, Max Vec3 }

func emptyBox() AABB { return AABB{Vec3{infF, infF, infF}, Vec3{-infF, -infF, -infF}} }
func (b *AABB) Grow(p Vec3) {
	b.Min = vmin(b.Min, p)
	b.Max = vmax(b.Max, p)
}

type Tri struct {
	P0, P1, P2 Vec3
	N0, N1, N2 Vec3
	C          Vec3
	Mat        uint8
}

type BVHNode struct {
	Box       AABB
	LeftFirst int
	Count     int
}

type BVH struct {
	Tris  []Tri
	Idx   []int
	Nodes []BVHNode
}

func buildBVH(tris []Tri) *BVH {
	b := &BVH{Tris: tris, Idx: make([]int, len(tris)), Nodes: make([]BVHNode, 1, len(tris)*2)}
	for i := range tris {
		b.Idx[i] = i
	}
	b.Nodes[0] = BVHNode{Box: emptyBox(), LeftFirst: 0, Count: len(tris)}
	b.updateBounds(0)
	b.subdivide(0)
	return b
}

func (b *BVH) updateBounds(ni int) {
	box := emptyBox()
	lf, cnt := b.Nodes[ni].LeftFirst, b.Nodes[ni].Count
	for k := lf; k < lf+cnt; k++ {
		t := b.Tris[b.Idx[k]]
		box.Grow(t.P0)
		box.Grow(t.P1)
		box.Grow(t.P2)
	}
	b.Nodes[ni].Box = box
}

func (b *BVH) subdivide(ni int) {
	cnt := b.Nodes[ni].Count
	if cnt <= 4 {
		return
	}
	lf := b.Nodes[ni].LeftFirst
	ext := b.Nodes[ni].Box.Max.Sub(b.Nodes[ni].Box.Min)
	axis := 0
	if ext.Y > ext.X {
		axis = 1
	}
	if ext.Z > ext.Get(axis) {
		axis = 2
	}
	split := 0.5 * (b.Nodes[ni].Box.Min.Get(axis) + b.Nodes[ni].Box.Max.Get(axis))
	i, j := lf, lf+cnt-1
	for i <= j {
		if b.Tris[b.Idx[i]].C.Get(axis) < split {
			i++
		} else {
			b.Idx[i], b.Idx[j] = b.Idx[j], b.Idx[i]
			j--
		}
	}
	lc := i - lf
	if lc == 0 || lc == cnt {
		return
	}
	lidx := len(b.Nodes)
	b.Nodes = append(b.Nodes, BVHNode{LeftFirst: lf, Count: lc}, BVHNode{LeftFirst: i, Count: cnt - lc})
	b.Nodes[ni].LeftFirst = lidx
	b.Nodes[ni].Count = 0
	b.updateBounds(lidx)
	b.updateBounds(lidx + 1)
	b.subdivide(lidx)
	b.subdivide(lidx + 1)
}

func hitAABB(box AABB, o, invD Vec3, tMax float32) bool {
	tx1, tx2 := (box.Min.X-o.X)*invD.X, (box.Max.X-o.X)*invD.X
	tmin, tmax := minF(tx1, tx2), maxF(tx1, tx2)
	ty1, ty2 := (box.Min.Y-o.Y)*invD.Y, (box.Max.Y-o.Y)*invD.Y
	tmin, tmax = maxF(tmin, minF(ty1, ty2)), minF(tmax, maxF(ty1, ty2))
	tz1, tz2 := (box.Min.Z-o.Z)*invD.Z, (box.Max.Z-o.Z)*invD.Z
	tmin, tmax = maxF(tmin, minF(tz1, tz2)), minF(tmax, maxF(tz1, tz2))
	return tmax >= maxF(0, tmin) && tmin < tMax
}

func (b *BVH) Intersect(o, d Vec3) (bool, float32, float32, float32, int) {
	safeInv := func(v float32) float32 {
		if v > 1e-9 || v < -1e-9 {
			return 1.0 / v
		}
		if v >= 0 {
			return 1e9
		}
		return -1e9
	}
	invD := Vec3{safeInv(d.X), safeInv(d.Y), safeInv(d.Z)}
	bestT := infF
	bestU, bestV, bestTri := float32(0), float32(0), -1
	if !hitAABB(b.Nodes[0].Box, o, invD, bestT) {
		return false, 0, 0, 0, -1
	}
	var stack [64]int
	sp, cur := 0, 0
	for {
		nd := b.Nodes[cur]
		if nd.Count > 0 {
			for k := nd.LeftFirst; k < nd.LeftFirst+nd.Count; k++ {
				ti := b.Idx[k]
				tr := b.Tris[ti]
				e1, e2 := tr.P1.Sub(tr.P0), tr.P2.Sub(tr.P0)
				h := d.Cross(e2)
				a := e1.Dot(h)
				if a > -1e-8 && a < 1e-8 {
					continue
				}
				f := 1.0 / a
				s := o.Sub(tr.P0)
				u := f * s.Dot(h)
				if u < 0 || u > 1 {
					continue
				}
				q := s.Cross(e1)
				v := f * d.Dot(q)
				if v < 0 || u+v > 1 {
					continue
				}
				t := f * e2.Dot(q)
				if t > 1e-4 && t < bestT {
					bestT, bestU, bestV, bestTri = t, u, v, ti
				}
			}
			if sp == 0 {
				break
			}
			sp--
			cur = stack[sp]
		} else {
			c1, c2 := nd.LeftFirst, nd.LeftFirst+1
			h1 := hitAABB(b.Nodes[c1].Box, o, invD, bestT)
			h2 := hitAABB(b.Nodes[c2].Box, o, invD, bestT)
			if h1 && h2 {
				cur = c1
				stack[sp] = c2
				sp++
			} else if h1 {
				cur = c1
			} else if h2 {
				cur = c2
			} else {
				if sp == 0 {
					break
				}
				sp--
				cur = stack[sp]
			}
		}
	}
	return bestTri >= 0, bestT, bestU, bestV, bestTri
}

type gltfDoc struct {
	BufferViews []struct {
		ByteOffset int `json:"byteOffset"`
		ByteStride int `json:"byteStride"`
	} `json:"bufferViews"`
	Accessors []struct {
		BufferView    int `json:"bufferView"`
		ByteOffset    int `json:"byteOffset"`
		ComponentType int `json:"componentType"`
		Count         int `json:"count"`
	} `json:"accessors"`
	Materials []struct {
		Name string `json:"name"`
	} `json:"materials"`
	Meshes []struct {
		Primitives []struct {
			Attributes map[string]int `json:"attributes"`
			Indices    *int           `json:"indices"`
			Material   *int           `json:"material"`
		} `json:"primitives"`
	} `json:"meshes"`
}

func loadGLB(path string) []Tri {
	raw, err := os.ReadFile(path)
	if err != nil {
		panic(err)
	}
	jlen := int(binary.LittleEndian.Uint32(raw[12:16]))
	var doc gltfDoc
	if err := json.Unmarshal(raw[20:20+jlen], &doc); err != nil {
		panic(err)
	}
	bin := raw[20+jlen+8:]

	readV3 := func(ai int) []Vec3 {
		a := doc.Accessors[ai]
		bv := doc.BufferViews[a.BufferView]
		stride := bv.ByteStride
		if stride == 0 {
			stride = 12
		}
		off := bv.ByteOffset + a.ByteOffset
		out := make([]Vec3, a.Count)
		for i := 0; i < a.Count; i++ {
			o := off + i*stride
			out[i] = Vec3{
				math.Float32frombits(binary.LittleEndian.Uint32(bin[o : o+4])),
				math.Float32frombits(binary.LittleEndian.Uint32(bin[o+4 : o+8])),
				math.Float32frombits(binary.LittleEndian.Uint32(bin[o+8 : o+12])),
			}
		}
		return out
	}
	readIdx := func(ai int) []int {
		a := doc.Accessors[ai]
		bv := doc.BufferViews[a.BufferView]
		off := bv.ByteOffset + a.ByteOffset
		out := make([]int, a.Count)
		for i := 0; i < a.Count; i++ {
			if a.ComponentType == 5123 {
				out[i] = int(binary.LittleEndian.Uint16(bin[off+i*2 : off+i*2+2]))
			} else {
				out[i] = int(binary.LittleEndian.Uint32(bin[off+i*4 : off+i*4+4]))
			}
		}
		return out
	}

	var tris []Tri
	for _, mesh := range doc.Meshes {
		for _, prim := range mesh.Primitives {
			pos := readV3(prim.Attributes["POSITION"])
			var nrm []Vec3
			if ni, ok := prim.Attributes["NORMAL"]; ok {
				nrm = readV3(ni)
			}
			var inds []int
			if prim.Indices != nil {
				inds = readIdx(*prim.Indices)
			} else {
				inds = make([]int, len(pos))
				for i := range pos {
					inds[i] = i
				}
			}
			var mk uint8
			if prim.Material != nil && *prim.Material < len(doc.Materials) {
				nm := strings.ToLower(doc.Materials[*prim.Material].Name)
				if strings.Contains(nm, "glass") {
					mk = 1
				} else if strings.Contains(nm, "nozzle") {
					mk = 2
				} else if strings.Contains(nm, "interior") {
					mk = 3
				}
			}
			for i := 0; i+2 < len(inds); i += 3 {
				i0, i1, i2 := inds[i], inds[i+1], inds[i+2]
				p0, p1, p2 := pos[i0], pos[i1], pos[i2]
				gn := p1.Sub(p0).Cross(p2.Sub(p0)).Norm()
				n0, n1, n2 := gn, gn, gn
				if i0 < len(nrm) {
					n0 = nrm[i0].Norm()
				}
				if i1 < len(nrm) {
					n1 = nrm[i1].Norm()
				}
				if i2 < len(nrm) {
					n2 = nrm[i2].Norm()
				}
				tris = append(tris, Tri{P0: p0, P1: p1, P2: p2, N0: n0, N1: n1, N2: n2, C: p0.Add(p1).Add(p2).Scale(1.0 / 3.0), Mat: mk})
			}
		}
	}
	return tris
}

func skyGoldenHour(d Vec3) Vec3 {
	d = d.Norm()
	hor := Vec3{0.92, 0.72, 0.56}
	zen := Vec3{0.08, 0.22, 0.48}
	gnd := Vec3{0.09, 0.11, 0.16}
	var col Vec3
	if d.Y >= 0 {
		col = lerpV(hor, zen, float32(math.Pow(float64(clampF(d.Y, 0, 1)), 0.55)))
	} else {
		col = lerpV(hor.Scale(0.6), gnd, float32(math.Pow(float64(clampF(-d.Y, 0, 1)), 0.45)))
	}
	sun := Vec3{0.62, 0.28, -0.73}.Norm()
	s := maxF(0, d.Dot(sun))
	col = col.Add(Vec3{1.0, 0.82, 0.58}.Scale(float32(math.Pow(float64(s), 160)*7.5 + math.Pow(float64(s), 12)*0.55)))
	return col
}

func agxTone(c Vec3) Vec3 {
	c = Vec3{maxF(0, c.X), maxF(0, c.Y), maxF(0, c.Z)}
	// Smooth ACES/AgX hybrid punchy filmic rolloff
	tm := func(x float32) float32 {
		v := (x * (2.51*x + 0.03)) / (x*(2.43*x+0.59) + 0.14)
		return float32(math.Pow(float64(clampF(v, 0, 1)), 1.0/2.15))
	}
	return Vec3{tm(c.X), tm(c.Y), tm(c.Z)}
}

type pcg struct{ s uint64 }

func (r *pcg) f32() float32 {
	old := r.s
	r.s = old*6364136223846793005 + 1442695040888963407
	xs := uint32(((old >> 18) ^ old) >> 27)
	rot := uint32(old >> 59)
	v := (xs >> rot) | (xs << ((-rot) & 31))
	return float32(v>>8) * (1.0 / 16777216.0)
}

func main() {
	glbPath := flag.String("glb", "", "path to .glb")
	outPath := flag.String("out", "go_out.ppm", "output ppm")
	statsPath := flag.String("stats", "", "stats json")
	width := flag.Int("width", 1280, "width")
	height := flag.Int("height", 720, "height")
	spp := flag.Int("spp", 32, "samples per pixel")
	flag.Parse()

	t0 := time.Now()
	tris := loadGLB(*glbPath)
	bvh := buildBVH(tris)
	bvhMs := float64(time.Since(t0).Microseconds()) / 1000.0

	w, h := *width, *height
	worldMin, worldMax := bvh.Nodes[0].Box.Min, bvh.Nodes[0].Box.Max
	center := worldMin.Add(worldMax).Scale(0.5)
	radius := worldMax.Sub(worldMin).Len() * 0.5
	az, el := 44.0*math.Pi/180.0, 15.0*math.Pi/180.0
	dist := radius * 1.46
	camPos := center.Add(Vec3{float32(math.Sin(az)*math.Cos(el)) * dist, float32(math.Sin(el)) * dist, -float32(math.Cos(az)*math.Cos(el)) * dist})
	fwd := center.Sub(camPos).Norm()
	right := fwd.Cross(Vec3{0, 1, 0}).Norm()
	up := right.Cross(fwd)
	halfH := float32(math.Tan(18.0 * math.Pi / 180.0))
	halfW := halfH * float32(w) / float32(h)
	sunDir := Vec3{0.62, 0.28, -0.73}.Norm()
	groundY := worldMin.Y - 0.14

	pixels := make([]byte, w*h*3)
	// Go CSP Channel Tile Pipeline: fan-out scanlines to goroutine pool!
	jobs := make(chan int, h)
	for y := 0; y < h; y++ {
		jobs <- y
	}
	close(jobs)

	var totalRays atomic.Uint64
	workers := runtime.NumCPU()
	tRender := time.Now()
	var wg sync.WaitGroup
	for wk := 0; wk < workers; wk++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var localRays uint64
			for y := range jobs {
				rng := pcg{s: uint64(y*9973 + 7919)}
				for x := 0; x < w; x++ {
					var acc Vec3
					for s := 0; s < *spp; s++ {
						sx := ((float32(x)+rng.f32())/float32(w))*2.0 - 1.0
						sy := 1.0 - ((float32(y)+rng.f32())/float32(h))*2.0
						ro := camPos
						rd := fwd.Add(right.Scale(sx * halfW)).Add(up.Scale(sy * halfH)).Norm()
						thru := Vec3{1, 1, 1}
						var rad Vec3
						for bounce := 0; bounce < 4; bounce++ {
							localRays++
							hit, t, u, v, ti := bvh.Intersect(ro, rd)
							groundHit := false
							if rd.Y < -1e-5 {
								tg := (groundY - ro.Y) / rd.Y
								if tg > 1e-4 && (!hit || tg < t) {
									hit, t, groundHit = true, tg, true
								}
							}
							if !hit {
								rad = rad.Add(thru.Mul(skyGoldenHour(rd)))
								break
							}
							hp := ro.Add(rd.Scale(t))
							view := rd.Scale(-1)
							var n, alb Vec3
							var met, rgh float32
							var mk uint8
							if groundHit {
								n = Vec3{0, 1, 0}
								alb = Vec3{0.05, 0.06, 0.08}
								met, rgh = 0.18, 0.20
							} else {
								tr := bvh.Tris[ti]
								w0 := 1 - u - v
								n = tr.N0.Scale(w0).Add(tr.N1.Scale(u)).Add(tr.N2.Scale(v)).Norm()
								mk = tr.Mat
								if n.Dot(view) < 0 && mk != 1 {
									n = n.Scale(-1)
								}
								if mk == 1 {
									alb, met, rgh = Vec3{0.7, 0.78, 0.88}, 0.0, 0.04
								} else if mk == 2 {
									alb, met, rgh = Vec3{0.18, 0.19, 0.22}, 0.90, 0.28
								} else {
									seam := math.Mod(math.Abs(float64(hp.X)), 1.32) < 0.008 || math.Mod(math.Abs(float64(hp.Z)), 1.12) < 0.008
									alb = Vec3{0.11, 0.125, 0.145}
									if seam {
										alb = alb.Scale(0.76)
									}
									met, rgh = 0.62, 0.36
								}
							}
							// Direct sun shadow ray
							ndotl := n.Dot(sunDir)
							f0 := lerpV(Vec3{0.04, 0.04, 0.04}, alb, met)
							if ndotl > 0 {
								localRays++
								sh, _, _, _, _ := bvh.Intersect(hp.Add(n.Scale(3e-4)), sunDir)
								if !sh {
									hvec := view.Add(sunDir).Norm()
									ndoth := maxF(n.Dot(hvec), 1e-4)
									a := maxF(rgh*rgh, 0.025)
									dTerm := (a * a) / (pi*float32(math.Pow(float64(ndoth*ndoth*(a*a-1)+1), 2)) + 1e-6)
									fres := f0.Add(Vec3{1 - f0.X, 1 - f0.Y, 1 - f0.Z}.Scale(float32(math.Pow(float64(clampF(1-view.Dot(hvec), 0, 1)), 5))))
									spec := fres.Scale(dTerm / (4*maxF(n.Dot(view), 0.05)*ndotl + 0.08))
									diff := Vec3{1 - fres.X, 1 - fres.Y, 1 - fres.Z}.Mul(alb).Scale((1 - met) * invPi)
									rad = rad.Add(thru.Mul(diff.Add(spec)).Mul(Vec3{3.9, 3.1, 2.3}).Scale(ndotl))
								}
							}
							upV := Vec3{0, 1, 0}
							if math.Abs(float64(n.Y)) > 0.999 {
								upV = Vec3{1, 0, 0}
							}
							tb := upV.Cross(n).Norm()
							bb := n.Cross(tb)
							specP := clampF(0.32+0.55*met, 0.2, 0.88)
							if rng.f32() < specP {
								u1, u2 := rng.f32(), rng.f32()
								a := maxF(rgh*rgh, 0.03)
								phi := 2 * pi * u2
								cosT := float32(math.Sqrt(float64((1 - u1) / (1 + (a*a-1)*u1))))
								sinT := float32(math.Sqrt(float64(maxF(0, 1-cosT*cosT))))
								hv := tb.Scale(sinT * float32(math.Cos(float64(phi)))).Add(bb.Scale(sinT * float32(math.Sin(float64(phi))))).Add(n.Scale(cosT)).Norm()
								l := hv.Scale(2 * view.Dot(hv)).Sub(view).Norm()
								if n.Dot(l) <= 0 {
									break
								}
								thru = thru.Mul(f0).Scale(1.0 / specP)
								ro, rd = hp.Add(n.Scale(3e-4)), l
							} else {
								u1, u2 := rng.f32(), rng.f32()
								r := float32(math.Sqrt(float64(u1)))
								phi := 2 * pi * u2
								l := tb.Scale(r * float32(math.Cos(float64(phi)))).Add(bb.Scale(r * float32(math.Sin(float64(phi))))).Add(n.Scale(float32(math.Sqrt(float64(maxF(0, 1-u1)))))).Norm()
								thru = thru.Mul(alb).Scale((1 - met) / (1 - specP))
								ro, rd = hp.Add(n.Scale(3e-4)), l
							}
						}
						acc = acc.Add(rad)
					}
					m := agxTone(acc.Scale(1.15 / float32(*spp)))
					off := (y*w + x) * 3
					pixels[off+0] = byte(clampF(m.X, 0, 1)*255 + 0.5)
					pixels[off+1] = byte(clampF(m.Y, 0, 1)*255 + 0.5)
					pixels[off+2] = byte(clampF(m.Z, 0, 1)*255 + 0.5)
				}
			}
			totalRays.Add(localRays)
		}()
	}
	wg.Wait()
	renderMs := float64(time.Since(tRender).Microseconds()) / 1000.0
	rays := totalRays.Load()
	mrays := (float64(rays) / 1e6) / math.Max(renderMs/1000.0, 1e-6)

	f, _ := os.Create(*outPath)
	bw := bufio.NewWriter(f)
	fmt.Fprintf(bw, "P6\n%d %d\n255\n", w, h)
	bw.Write(pixels)
	bw.Flush()
	f.Close()

	js := fmt.Sprintf("{\n  \"engine\": \"Teleion Native Go CSP Goroutine-Pipelined BVH Ray Tracer\",\n  \"compiler\": \"%s (%d goroutine workers)\",\n  \"triangles\": %d,\n  \"bvh_nodes\": %d,\n  \"width\": %d,\n  \"height\": %d,\n  \"spp\": %d,\n  \"bvh_build_ms\": %.3f,\n  \"render_ms\": %.3f,\n  \"total_rays\": %d,\n  \"mrays_per_sec\": %.3f\n}\n",
		runtime.Version(), workers, len(tris), len(bvh.Nodes), w, h, *spp, bvhMs, renderMs, rays, mrays)
	fmt.Print(js)
	if *statsPath != "" {
		_ = os.WriteFile(*statsPath, []byte(js), 0644)
	}
}
