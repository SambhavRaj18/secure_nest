@echo off
echo ========================================================
echo Generating Public Link for Secure Nest...
echo ========================================================
echo.
echo IMPORTANT: When the link appears below, copy it and send it to your sister!
echo Leave this window open for as long as she needs access.
echo.
ssh -R 80:localhost:5000 serveo.net
pause
