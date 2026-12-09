#!/bin/bash
# Local test of watch_run.sh with fake trainers. Expected:
#  A (hang after "Number of train images", with a child process): exit 124, "WATCHDOG HANG", child killed.
#  B (steady progress, then exit 0): exit 0, no WATCHDOG line.
#  C (old log content contains progress lines; new run hangs before arming): runs to its own exit 7 (not armed).
#  D (progress, then exits 3 by itself): exit 3.
W=/tmp/visown_ft/watch_run.sh
D=/tmp/visown_ft/wdtest
export WATCHDOG_POLL=1
rm -f $D/*.log $D/child.pid

# A: hang; spawns a child that must die with the group
cat > $D/fakeA.sh <<'EOF'
#!/bin/bash
echo "x : Number of train images: 10" >> $1
sleep 1000 & echo $! > /tmp/visown_ft/wdtest/child.pid
sleep 1000
EOF
# B: progress every 2 s for 10 s
cat > $D/fakeB.sh <<'EOF'
#!/bin/bash
echo "x : Number of train images: 10" >> $1
for i in 1 2 3 4 5; do sleep 2; echo "<epoch: 0, iter: $i, lr:1e-4> G_loss: 1" >> $1; done
exit 0
EOF
# C: never writes Number of train images in this run
cat > $D/fakeC.sh <<'EOF'
#!/bin/bash
sleep 8; exit 7
EOF
# D: progress then rc 3
cat > $D/fakeD.sh <<'EOF'
#!/bin/bash
echo "x : Number of train images: 10" >> $1
sleep 2; echo "Average PSNR: 27 dB" >> $1; exit 3
EOF
chmod +x $D/fake*.sh

$W $D/a.log 5 -- $D/fakeA.sh $D/a.log; echo "A rc=$?"
sleep 1; c=$(cat $D/child.pid); kill -0 $c 2>/dev/null && echo "A child $c STILL ALIVE (FAIL)" || echo "A child killed"
$W $D/b.log 5 -- $D/fakeB.sh $D/b.log; echo "B rc=$?"
printf 'old : Number of train images: 1\n<iter: 5> wall\n' > $D/c.log
$W $D/c.log 3 -- $D/fakeC.sh; echo "C rc=$?"
$W $D/d.log 5 -- $D/fakeD.sh $D/d.log; echo "D rc=$?"
