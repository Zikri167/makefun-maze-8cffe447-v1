import os
import sys

# TABLES[j] maps a maze byte to bit j when the cell is open ('.', 'S', 'E'),
# else 0.  Summing the eight strided slices packs one bit per cell, in
# row-major order with the newline of each row kept as a wall bit, so the
# stride is C + 1 and left/right moves can never wrap to the next row.
TABLES = []
for _j in range(8):
    _t = bytearray(256)
    for _ch in b".SE":
        _t[_ch] = 1 << _j
    TABLES.append(bytes(_t))
TABLES = tuple(TABLES)


def cell_bfs(maze, s, e, w):
    # Plain level BFS on a flat bytearray.  Visited cells are overwritten
    # with '#'; a padding run of '#' at the end makes every out-of-grid
    # neighbour (including negative indices from the top row) read as wall.
    grid = bytearray(maze.replace(b"\n", b"#"))
    grid += b"#" * (w + 2)
    grid[s] = 35
    queue = [s]
    append = queue.append
    head = 0
    dist = 0
    while head < len(queue):
        dist += 1
        end = len(queue)
        while head < end:
            pos = queue[head]
            head += 1
            q = pos + 1
            if grid[q] != 35:
                if q == e:
                    return dist
                grid[q] = 35
                append(q)
            q = pos - 1
            if grid[q] != 35:
                if q == e:
                    return dist
                grid[q] = 35
                append(q)
            q = pos + w
            if grid[q] != 35:
                if q == e:
                    return dist
                grid[q] = 35
                append(q)
            q = pos - w
            if grid[q] != 35:
                if q == e:
                    return dist
                grid[q] = 35
                append(q)
    return -1


def bit_bfs(maze, s, e, w):
    # Level BFS where the frontier and the unvisited-open set are Python
    # integers used as bit sets: one level is a few big-int shifts/ors done
    # in C, however wide the frontier is.  That wins while the frontier is
    # wide, but a long thin corridor needs one level per move, so if the
    # frontier stays narrow the search restarts as a per-cell BFS, whose
    # cost follows the number of cells instead of moves x grid size.
    if s > e:
        s, e = e, s
    t0, t1, t2, t3, t4, t5, t6, t7 = TABLES
    avail = (
        int.from_bytes(maze[0::8].translate(t0), "little")
        + int.from_bytes(maze[1::8].translate(t1), "little")
        + int.from_bytes(maze[2::8].translate(t2), "little")
        + int.from_bytes(maze[3::8].translate(t3), "little")
        + int.from_bytes(maze[4::8].translate(t4), "little")
        + int.from_bytes(maze[5::8].translate(t5), "little")
        + int.from_bytes(maze[6::8].translate(t6), "little")
        + int.from_bytes(maze[7::8].translate(t7), "little")
    )
    frontier = 1 << s
    target = 1 << e
    avail ^= frontier
    # Two abort checks, on how many new cells 32 levels reach.  A corridor
    # frontier stays a few cells wide from the start, so a tiny growth at
    # level 128 already gives it away; a frontier that is still narrow at
    # level 384 is likewise cheaper to walk cell by cell.  No checks after
    # that: a frontier narrowing late is just the search finishing, and
    # restarting then would waste all the work already done.  Wide-frontier
    # mazes (open, random, looped) grow by thousands of cells per check and
    # never abort.
    n = len(maze)
    limit_early = 128 + n // 1000
    limit_late = 82 + (n * 88) // 10000
    dist = 0
    prev_avail = -1
    while frontier:
        for _ in range(32):
            dist += 1
            frontier = (
                (frontier << 1)
                | (frontier >> 1)
                | (frontier << w)
                | (frontier >> w)
            ) & avail
            if frontier & target:
                return dist
            if not frontier:
                return -1
            avail ^= frontier
        if dist in (96, 128, 352, 384):
            now_avail = avail.bit_count()
            if prev_avail >= 0:
                growth = prev_avail - now_avail
                if dist == 128 and growth < limit_early:
                    return None
                if dist == 384 and growth < limit_late:
                    return None
            prev_avail = now_avail
    return -1


def solve_one(maze):
    s = maze.find(83)
    e = maze.find(69)
    nl = maze.find(10)
    n = len(maze)
    w = (nl if nl >= 0 else n) + 1
    if nl < 0 or nl == 1:
        # A single row or a single column: only the cells between S and E
        # can block the way.
        lo, hi = (s, e) if s < e else (e, s)
        if maze.find(35, lo, hi) >= 0:
            return -1
        return (hi - lo) // (w if nl == 1 else 1)
    d = s - e
    if d == w or d == -w or ((d == 1 or d == -1) and s // w == e // w):
        return 1
    if n > 3000:
        # S or E shut in by walls on every side: no path, and no need to
        # build a bit set for a large maze just to find that out.  The
        # newline bytes beside edge cells read as walls here, as they should.
        for p in (s, e):
            if not (
                (p + 1 < n and maze[p + 1] in b".SE")
                or (p > 0 and maze[p - 1] in b".SE")
                or (p + w < n and maze[p + w] in b".SE")
                or (p >= w and maze[p - w] in b".SE")
            ):
                return -1
    # Wall density from a middle sample (the whole maze when it is small):
    # dense mazes are corridor mazes, where per-cell BFS beats bit sets;
    # a sample with no wall at all is worth a full count, since a wall-free
    # grid is answered by the Manhattan distance alone.
    sample = maze[n // 2:n // 2 + 8192] if n > 16384 else maze
    walls = sample.count(35)
    if walls == 0:
        if n <= 16384 or maze.count(35) == 0:
            sr, sc = divmod(s, w)
            er, ec = divmod(e, w)
            return abs(sr - er) + abs(sc - ec)
    elif n > 3000 and walls * 20 >= len(sample) * 9:
        return cell_bfs(maze, s, e, w)
    ans = bit_bfs(maze, s, e, w)
    if ans is None:
        return cell_bfs(maze, s, e, w)
    return ans


def main():
    if len(sys.argv) > 2:
        inp, outp = sys.argv[1], sys.argv[2]
    else:
        name = os.listdir("/input")[0]
        inp = "/input/" + name
        outp = "/output/" + name[:-3] + ".out"
    with open(inp, "rb") as f:
        data = f.read()
    answers = [str(solve_one(m)) for m in data.rstrip(b"\n").split(b"\n\n")]
    with open(outp, "wb") as f:
        f.write(("\n".join(answers) + "\n").encode())


if __name__ == "__main__":
    main()
