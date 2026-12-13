#!/usr/bin/env bash
set -euo pipefail

# On macOS, fall back to Homebrew OpenJDK if no system JDK is registered.
if [[ "$(uname -s)" == "Darwin" ]] && ! java -version >/dev/null 2>&1; then
    for candidate in \
        /opt/homebrew/opt/openjdk@17/bin \
        /opt/homebrew/opt/openjdk@21/bin \
        /opt/homebrew/opt/openjdk@11/bin \
        /opt/homebrew/opt/openjdk/bin \
        /usr/local/opt/openjdk@17/bin \
        /usr/local/opt/openjdk@21/bin \
        /usr/local/opt/openjdk@11/bin \
        /usr/local/opt/openjdk/bin; do
        if [[ -x "$candidate/javac" ]]; then
            export PATH="$candidate:$PATH"
            break
        fi
    done
fi

cd gym_microrts/microrts

rm -rf build microrts.jar
mkdir build
javac -d "./build" -cp "./lib/*" -sourcepath "./src" $(find ./src -name "*.java")
cp -a lib/. build/

# hack to remove the weka dependency in build time
# we don't use weka anyway yet it's a 10 MB package
rm -f build/weka.jar
rm -rf build/bots

cd build
for i in *.jar; do
    echo "adding dependency $i"
    jar xf "$i"
done
jar cf microrts.jar *
mv microrts.jar ../microrts.jar
cd ..
rm -rf build
