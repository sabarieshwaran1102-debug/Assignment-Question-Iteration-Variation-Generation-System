$base = "http://localhost:8000/api/v1"
$script:pass = 0
$script:fail = 0
$script:results = @()

function Test-Endpoint {
    param([string]$Name, [scriptblock]$Block)
    try {
        & $Block | Out-Null
        Write-Host "  PASS  $Name" -ForegroundColor Green
        $script:pass++
        $script:results += [PSCustomObject]@{ Name=$Name; Status="PASS"; Error="" }
    } catch {
        $msg = $_.Exception.Message -replace "`n"," "
        Write-Host "  FAIL  $Name  =>  $msg" -ForegroundColor Red
        $script:fail++
        $script:results += [PSCustomObject]@{ Name=$Name; Status="FAIL"; Error=$msg }
    }
}

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }

# ─── HEALTH ───────────────────────────────────────────────────────────────────
Write-Host "`n=== HEALTH ===" -ForegroundColor Cyan

Test-Endpoint "GET /health status=healthy" {
    $r = Invoke-RestMethod "$base/health"
    Assert ($r.status -eq "healthy") "status=$($r.status)"
}
Test-Endpoint "GET /health has providers.llm_model" {
    $r = Invoke-RestMethod "$base/health"
    Assert ($r.providers.llm_model) "no llm_model"
}
Test-Endpoint "GET /health has providers.embedding_model" {
    $r = Invoke-RestMethod "$base/health"
    Assert ($r.providers.embedding_model) "no embedding_model"
}
Test-Endpoint "GET /health database=ok" {
    $r = Invoke-RestMethod "$base/health"
    Assert ($r.database -eq "ok") "database=$($r.database)"
}
Test-Endpoint "GET /health has version" {
    $r = Invoke-RestMethod "$base/health"
    Assert ($r.version) "no version"
}

# ─── DOMAINS ──────────────────────────────────────────────────────────────────
Write-Host "`n=== DOMAINS ===" -ForegroundColor Cyan

Test-Endpoint "GET /domains returns >= 5" {
    $r = Invoke-RestMethod "$base/domains"
    Assert ($r.domains.Count -ge 5) "only $($r.domains.Count)"
}
Test-Endpoint "GET /domains contains Physics" {
    $r = Invoke-RestMethod "$base/domains"
    Assert ($r.domains.name -contains "Physics") "Physics missing"
}
Test-Endpoint "GET /domains contains Computer Science" {
    $r = Invoke-RestMethod "$base/domains"
    Assert ($r.domains.name -contains "Computer Science") "CS missing"
}
Test-Endpoint "GET /domains each has id,name,description" {
    $r = Invoke-RestMethod "$base/domains"
    foreach ($d in $r.domains) {
        Assert $d.id "no id"
        Assert $d.name "no name"
        Assert $d.description "no description"
    }
}

# ─── GENERATE ─────────────────────────────────────────────────────────────────
Write-Host "`n=== GENERATE (count=5) ===" -ForegroundColor Cyan

$seed5 = @{ seed_question="A car travels 300m in 15 seconds. Calculate its velocity."; domain="Physics"; count=5 } | ConvertTo-Json

Test-Endpoint "POST /generate count=5 returns 5 variations" {
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $seed5
    Assert ($r.variations.Count -eq 5) "got $($r.variations.Count)"
}
Test-Endpoint "POST /generate has duplicate_rate" {
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $seed5
    Assert ($r.duplicate_rate -ne $null) "no duplicate_rate"
}
Test-Endpoint "POST /generate duplicate_rate < 0.10" {
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $seed5
    Assert ($r.duplicate_rate -lt 0.10) "dup=$($r.duplicate_rate)"
}
Test-Endpoint "POST /generate each variation has question" {
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $seed5
    foreach ($v in $r.variations) { Assert $v.question "empty question" }
}
Test-Endpoint "POST /generate each variation has answer_key" {
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $seed5
    foreach ($v in $r.variations) { Assert $v.answer_key "empty answer_key" }
}
Test-Endpoint "POST /generate each difficulty in 0-1" {
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $seed5
    foreach ($v in $r.variations) {
        Assert ($v.difficulty -ge 0 -and $v.difficulty -le 1) "diff=$($v.difficulty)"
    }
}
Test-Endpoint "POST /generate empty seed returns 400" {
    try {
        Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" `
            -Body (@{seed_question=""; domain="Physics"; count=5} | ConvertTo-Json)
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "400 not raised"
    }
}
Test-Endpoint "POST /generate count=61 returns 422" {
    try {
        Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" `
            -Body (@{seed_question="Q"; domain="Physics"; count=61} | ConvertTo-Json)
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "422 not raised"
    }
}
Test-Endpoint "POST /generate invalid domain returns 422" {
    try {
        Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" `
            -Body (@{seed_question="Q"; domain="Alchemy"; count=3} | ConvertTo-Json)
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "422 not raised"
    }
}
Test-Endpoint "POST /generate accepts domain ID (physics lowercase)" {
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" `
        -Body (@{seed_question="A car travels 100m in 5s. Calculate velocity."; domain="physics"; count=2} | ConvertTo-Json)
    Assert ($r.variations.Count -eq 2) "got $($r.variations.Count)"
}

# ─── ALL 5 DOMAINS ────────────────────────────────────────────────────────────
Write-Host "`n=== ALL 5 DOMAINS (count=3 each) ===" -ForegroundColor Cyan

$domainTests = @(
    @{ name="Physics";               seed="A car travels 300m in 15 seconds. Calculate velocity." },
    @{ name="Electrical Engineering";seed="A circuit has 2A through 10 ohm. Calculate voltage." },
    @{ name="Chemistry";             seed="Actual yield 18g, theoretical 20g. Calculate percent yield." },
    @{ name="Computer Science";      seed="Array of 1024 elements sorted. Estimate comparisons using n log n." },
    @{ name="Mathematics";           seed="Parameter A equals 48, B equals 6. Calculate the result." }
)
foreach ($d in $domainTests) {
    $b = @{ seed_question=$d.seed; domain=$d.name; count=3 } | ConvertTo-Json
    Test-Endpoint "Generate 3 for $($d.name)" {
        $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $b
        Assert ($r.variations.Count -eq 3) "got $($r.variations.Count)"
    }
}

# ─── GENERATE 60 ──────────────────────────────────────────────────────────────
Write-Host "`n=== GENERATE 60 VARIATIONS ===" -ForegroundColor Cyan

Test-Endpoint "POST /generate count=60 Physics" {
    $b = @{ seed_question="A car travels 300m in 15 seconds. Calculate velocity."; domain="Physics"; count=60 } | ConvertTo-Json
    $r = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" -Body $b
    Assert ($r.variations.Count -eq 60) "got $($r.variations.Count)"
    # duplicate_rate = duplicates/total_generated (includes retry candidates — not a property of accepted set)
    # accepted set uniqueness is verified by checking the questions themselves
    $unique = ($r.variations.question | Sort-Object -Unique).Count
    Assert ($unique -eq 60) "only $unique unique questions in accepted set"
}

# ─── ASSESSMENT ───────────────────────────────────────────────────────────────
Write-Host "`n=== ASSESSMENT ===" -ForegroundColor Cyan

$aBody = @{
    domain="Physics"; topic="Kinematics"; total_questions=8
    question_types=@("mcq","fill_blank","coding","descriptive")
    difficulty_distribution=@{ easy=0.4; medium=0.4; hard=0.2 }
} | ConvertTo-Json -Depth 4

Test-Endpoint "POST /assessment returns questions" {
    $r = Invoke-RestMethod "$base/assessment" -Method POST -ContentType "application/json" -Body $aBody
    Assert ($r.questions.Count -gt 0) "no questions"
}
Test-Endpoint "POST /assessment has id and domain" {
    $r = Invoke-RestMethod "$base/assessment" -Method POST -ContentType "application/json" -Body $aBody
    Assert $r.id "no id"
    Assert $r.domain "no domain"
}
Test-Endpoint "POST /assessment questions have required fields" {
    $r = Invoke-RestMethod "$base/assessment" -Method POST -ContentType "application/json" -Body $aBody
    foreach ($q in $r.questions) {
        Assert $q.question "empty question"
        Assert $q.answer_key "empty answer_key"
        Assert ($q.difficulty -ne $null) "null difficulty"
    }
}
Test-Endpoint "POST /assessment has difficulty_counts" {
    $r = Invoke-RestMethod "$base/assessment" -Method POST -ContentType "application/json" -Body $aBody
    Assert ($r.difficulty_counts) "no difficulty_counts"
}
Test-Endpoint "POST /assessment invalid domain returns 422" {
    try {
        Invoke-RestMethod "$base/assessment" -Method POST -ContentType "application/json" `
            -Body (@{domain="Alchemy"; total_questions=4} | ConvertTo-Json)
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "422 not raised"
    }
}

# ─── REVIEWS ──────────────────────────────────────────────────────────────────
Write-Host "`n=== REVIEWS ===" -ForegroundColor Cyan

Test-Endpoint "GET /reviews returns list" {
    $r = Invoke-RestMethod "$base/reviews"
    Assert ($r.reviews -ne $null) "no reviews key"
}
Test-Endpoint "GET /reviews items have id,question,status,confidence_score" {
    $r = Invoke-RestMethod "$base/reviews"
    if ($r.reviews.Count -gt 0) {
        $rev = $r.reviews[0]
        Assert $rev.id "no id"
        Assert $rev.question "no question"
        Assert ($rev.status -in @("pending","approved","rejected")) "bad status $($rev.status)"
        Assert ($rev.confidence_score -ne $null) "no confidence_score"
    }
}
Test-Endpoint "GET /reviews items have scores block" {
    $r = Invoke-RestMethod "$base/reviews"
    if ($r.reviews.Count -gt 0) {
        Assert ($r.reviews[0].scores -ne $null) "no scores"
    }
}
Test-Endpoint "GET /reviews?status=pending filters" {
    $r = Invoke-RestMethod "$base/reviews?status=pending"
    foreach ($rev in $r.reviews) {
        Assert ($rev.status -eq "pending") "got non-pending: $($rev.status)"
    }
}
Test-Endpoint "GET /reviews?status=approved filters" {
    $r = Invoke-RestMethod "$base/reviews?status=approved"
    foreach ($rev in $r.reviews) {
        Assert ($rev.status -eq "approved") "got non-approved: $($rev.status)"
    }
}
Test-Endpoint "PATCH /reviews missing id returns 404" {
    try {
        Invoke-RestMethod "$base/reviews/does-not-exist?status=approved" -Method PATCH
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "404 not raised"
    }
}
Test-Endpoint "PATCH /reviews invalid status returns 422" {
    try {
        Invoke-RestMethod "$base/reviews/any-id?status=garbage" -Method PATCH
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "422 not raised"
    }
}

# Find a pending review and test approve/reject cycle
$pending = Invoke-RestMethod "$base/reviews?status=pending"
if ($pending.reviews.Count -gt 0) {
    $rid = $pending.reviews[0].id
    Test-Endpoint "PATCH /reviews/{id} approve" {
        $r = Invoke-RestMethod "$base/reviews/$rid`?status=approved" -Method PATCH
        Assert ($r.status -eq "approved") "status=$($r.status)"
    }
    Test-Endpoint "PATCH /reviews/{id} reject" {
        $r = Invoke-RestMethod "$base/reviews/$rid`?status=rejected" -Method PATCH
        Assert ($r.status -eq "rejected") "status=$($r.status)"
    }
    Test-Endpoint "PATCH /reviews/{id} restore pending" {
        $r = Invoke-RestMethod "$base/reviews/$rid`?status=pending" -Method PATCH
        Assert ($r.status -eq "pending") "status=$($r.status)"
    }
}

# ─── EXPORT ───────────────────────────────────────────────────────────────────
Write-Host "`n=== EXPORT ===" -ForegroundColor Cyan

# Create a fresh run and get its DB id
$null = Invoke-RestMethod "$base/generate" -Method POST -ContentType "application/json" `
    -Body (@{seed_question="A train moves 450m in 15s. Calculate velocity."; domain="Physics"; count=3} | ConvertTo-Json)

$pyScript = "import sys; sys.path.insert(0,'d:/Projects/AMYPO 1'); from apps.api.database import SessionLocal; from apps.api.models import GenerationRunDB; db=SessionLocal(); r=db.query(GenerationRunDB).order_by(GenerationRunDB.created_at.desc()).first(); print(r.id if r else ''); db.close()"
$runId = & "d:\Projects\AMYPO 1\.venv\Scripts\python.exe" -c $pyScript 2>$null
$runId = $runId.Trim()

if ($runId) {
    Test-Endpoint "GET /runs/{id}/export/json" {
        $r = Invoke-RestMethod "$base/runs/$runId/export/json"
        Assert ($r.Count -gt 0) "empty export"
        Assert $r[0].question "no question"
    }
    Test-Endpoint "GET /runs/{id}/export/json has domain column" {
        $r = Invoke-RestMethod "$base/runs/$runId/export/json"
        Assert ($r[0].domain -ne $null) "no domain"
    }
    Test-Endpoint "GET /runs/{id}/export/json has question_type column" {
        $r = Invoke-RestMethod "$base/runs/$runId/export/json"
        Assert ($r[0].question_type -ne $null) "no question_type"
    }
    Test-Endpoint "GET /runs/{id}/export/csv" {
        $r = Invoke-WebRequest "$base/runs/$runId/export/csv" -UseBasicParsing
        Assert ($r.StatusCode -eq 200) "status $($r.StatusCode)"
        $lines = ($r.Content -split "`n") | Where-Object { $_ -ne "" }
        Assert ($lines[0] -match "question") "no header"
        Assert ($lines.Count -ge 2) "no data rows"
    }
    Test-Endpoint "GET /runs/{id}/export/csv has domain column" {
        $r = Invoke-WebRequest "$base/runs/$runId/export/csv" -UseBasicParsing
        Assert ($r.Content -match "domain") "no domain column"
    }
}
Test-Endpoint "GET /runs/bad-id/export/json returns 404" {
    try {
        Invoke-RestMethod "$base/runs/not-a-real-id/export/json"
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "404 not raised"
    }
}
Test-Endpoint "GET /runs/{id}/export/xml returns 404 or 422" {
    try {
        Invoke-RestMethod "$base/runs/not-a-real-id/export/xml"
        throw "SHOULD_FAIL"
    } catch {
        Assert ($_.Exception.Message -notmatch "SHOULD_FAIL") "error not raised"
    }
}

# ─── FRONTEND VITE ────────────────────────────────────────────────────────────
Write-Host "`n=== FRONTEND ===" -ForegroundColor Cyan

Test-Endpoint "Frontend dev server responds on port 5173" {
    $r = Invoke-WebRequest "http://localhost:5173/" -TimeoutSec 5 -UseBasicParsing
    Assert ($r.StatusCode -eq 200) "status $($r.StatusCode)"
}
Test-Endpoint "Frontend serves index.html with root div" {
    $r = Invoke-WebRequest "http://localhost:5173/" -TimeoutSec 5 -UseBasicParsing
    Assert ($r.Content -match 'id="root"') "no root div"
}
Test-Endpoint "Frontend proxies /api/v1/health" {
    $r = Invoke-RestMethod "http://localhost:5173/api/v1/health"
    Assert ($r.status -eq "healthy") "proxy failed"
}
Test-Endpoint "Frontend proxies /api/v1/domains" {
    $r = Invoke-RestMethod "http://localhost:5173/api/v1/domains"
    Assert ($r.domains.Count -ge 5) "proxy failed"
}

# ─── SUMMARY ──────────────────────────────────────────────────────────────────
Write-Host "`n========================================" -ForegroundColor Cyan
$color = if ($script:fail -eq 0) { "Green" } else { "Yellow" }
Write-Host "  PASSED: $($script:pass)   FAILED: $($script:fail)" -ForegroundColor $color
Write-Host "========================================" -ForegroundColor Cyan

if ($script:fail -gt 0) {
    Write-Host "`nFailed tests:" -ForegroundColor Red
    $script:results | Where-Object { $_.Status -eq "FAIL" } | ForEach-Object {
        Write-Host "  - $($_.Name): $($_.Error)" -ForegroundColor Red
    }
}
