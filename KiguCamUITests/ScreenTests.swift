import XCTest

final class ScreenTests: XCTestCase {
    private func shot(_ name: String) {
        let kept = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        kept.name = name
        kept.lifetime = .keepAlways
        add(kept)
    }

    func testPhotoTurnsIntoAMaskAndBack() throws {
        let app = XCUIApplication()
        app.launchEnvironment["TEST_PHOTO"] = try XCTUnwrap(Bundle(for: Self.self).path(forResource: "woman", ofType: "jpg"))
        app.launch()
        let wear = app.buttons["탈 보기"]
        XCTAssertTrue(wear.waitForExistence(timeout: 30))
        XCTAssertTrue(wear.wait(for: \.isEnabled, toEqual: true, timeout: 60))
        shot("screen-recognition")
        wear.tap()
        for name in ["보리", "설아", "유자", "노을"] {
            app.buttons["\(name) 탈"].tap()
            XCTAssertTrue(app.descendants(matching: .any)["\(name) 탈을 쓴 사진"].waitForExistence(timeout: 30))
            shot("screen-result-\(name)")
        }
        app.buttons["다시 찍기"].tap()
        let alert = XCUIApplication(bundleIdentifier: "com.apple.springboard").alerts.firstMatch      // camera permission
        if alert.waitForExistence(timeout: 10) { alert.buttons.element(boundBy: 1).tap() }
        XCTAssertTrue(app.buttons["사진 찍기"].waitForExistence(timeout: 10))
        shot("screen-camera")
    }
}
