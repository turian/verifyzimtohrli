// An independent producer of the v1 codec fixture and its three negative controls.
// All observations describe a two-sample running sum, not a Zimtohrli execution.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
)

type object = map[string]any

func array(dtype string, axes []string, shape []int, words ...uint64) object {
	width := 4
	if dtype == "f64" {
		width = 8
	}
	hex := make([]string, len(words))
	digest := sha256.New()
	for i, bits := range words {
		hex[i] = fmt.Sprintf("%0*x", width*2, bits)
		var word [8]byte
		binary.LittleEndian.PutUint64(word[:], bits)
		digest.Write(word[:width])
	}
	return object{"axes": axes, "shape": shape, "origin": make([]int, len(axes)),
		"valid": shape, "dtype": dtype, "words": hex, "sha256": fmt.Sprintf("%x", digest.Sum(nil))}
}

func f32(v float32) uint64 { return uint64(math.Float32bits(v)) }

func derived(name string, data object) object {
	return object{"name": name, "required": true, "data": data, "authority": "derived", "reason": nil}
}

func main() {
	fault := flag.String("fault", "", "transpose, hash, or duplicate")
	flag.Parse()
	signal := func(second float32) object {
		return array("f32", []string{"channel", "sample"}, []int{1, 2},
			f32(float32(math.Copysign(0, -1))), f32(second))
	}
	reference := signal(0.5)
	row := object{
		"id": "two-samples",
		"fixture": object{"recipe": "codec-v1: mono negative zero followed by +1/2 vs -1/4",
			"sample_rate": 48000, "units": "normalized", "reference": reference, "estimate": signal(-0.25)},
		"trace": []object{
			derived("sum.before", array("f32", []string{"sample"}, []int{2}, 0, 0)),
			derived("sum.after", array("f32", []string{"sample"}, []int{2}, 0, f32(0.5))),
			derived("positive", array("u32", []string{"sample"}, []int{2}, 0, 1)),
			derived("path", array("u32", []string{"step", "coordinate"}, []int{2, 2}, 0, 0, 1, 1)),
			{"name": "simd", "required": false, "authority": "unavailable", "data": nil, "reason": "analytical example"},
		},
		"result": []object{derived("sum_difference", array("f64", []string{}, []int{}, math.Float64bits(0.75)))},
	}
	cases := []object{row}
	switch *fault {
	case "":
	case "transpose":
		reference["axes"] = []string{"sample", "channel"}
	case "hash":
		reference["sha256"] = fmt.Sprintf("%064x", 1)
	case "duplicate":
		cases = append(cases, row)
	default:
		fmt.Fprintln(os.Stderr, "unknown fault", *fault)
		os.Exit(2)
	}
	doc := object{"version": 1, "profile": "codec-example", "source_revision": "running-sum-v1",
		"policy_id": "codec-only", "policy_sha256": fmt.Sprintf("%x", sha256.Sum256([]byte("codec-only"))),
		"execution": "analytical, binary32 running sums and binary64 difference", "redistribution": "private",
		"cases": cases}
	out := json.NewEncoder(os.Stdout)
	out.SetIndent("", "  ")
	if err := out.Encode(doc); err != nil {
		panic(err)
	}
}
