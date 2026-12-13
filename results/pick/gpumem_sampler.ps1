param([int]$procId, [string]$out, [string]$train)
while (Get-Process -Id $procId -ErrorAction SilentlyContinue) {
  $c = (Get-Counter "\GPU Process Memory(pid_$($procId)_*)\Dedicated Usage","\GPU Process Memory(pid_$($procId)_*)\Shared Usage" -ErrorAction SilentlyContinue).CounterSamples
  $d = [int](($c | ? { $_.Path -like '*dedicated*' } | Measure-Object CookedValue -Sum).Sum/1MB)
  $s = [int](($c | ? { $_.Path -like '*shared*' } | Measure-Object CookedValue -Sum).Sum/1MB)
  $ws = [int]((Get-Process -Id $procId).WorkingSet64/1MB)
  $u = (Get-Content $train -Tail 1) -replace '.*"update": (\d+).*','$1'
  "$(Get-Date -Format HH:mm:ss) u=$u dedicated=$d shared=$s ram=$ws" | Out-File -Append -Encoding utf8 $out
  Start-Sleep 60
}
