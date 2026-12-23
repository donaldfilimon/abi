// Scratch window for the opt-in desktop tests. It keeps nothing.
#import <Cocoa/Cocoa.h>

@interface Scratch : NSObject <NSApplicationDelegate>
@property(strong) NSWindow *window;
@property(strong) NSTextField *empty;
@property(strong) NSTextField *filled;
@property(strong) NSTextField *secret;
@end

@implementation Scratch
- (NSTextField *)field:(NSTextField *)field at:(CGFloat)y name:(NSString *)name {
    field.frame = NSMakeRect(20, y, 260, 24);
    field.accessibilityIdentifier = name;
    [self.window.contentView addSubview:field];
    return field;
}
- (NSButton *)button:(NSString *)title at:(NSPoint)origin {
    NSButton *button = [NSButton buttonWithTitle:title target:self action:@selector(pressed:)];
    button.frame = NSMakeRect(origin.x, origin.y, 90, 30);
    [self.window.contentView addSubview:button];
    return button;
}
- (void)pressed:(id)sender {
    // Reported by the app itself, so the test does not trust the adapter's word.
    printf("pressed %s|%s|%s|%lu\n", [sender title].UTF8String, self.empty.stringValue.UTF8String,
           self.filled.stringValue.UTF8String, (unsigned long)self.secret.stringValue.length);
    fflush(stdout);
}
- (void)applicationDidFinishLaunching:(NSNotification *)note {
    self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(200, 200, 300, 260)
                                              styleMask:NSWindowStyleMaskTitled
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    self.window.title = @"ABI desktop test";
    self.empty = [self field:[NSTextField new] at:210 name:@"scratch.empty"];
    self.filled = [self field:[NSTextField new] at:175 name:@"scratch.filled"];
    self.filled.stringValue = @"keep me";
    self.secret = [self field:[NSSecureTextField new] at:140 name:@"scratch.secret"];
    [self button:@"Save" at:NSMakePoint(20, 60)];
    [self button:@"Twin" at:NSMakePoint(110, 60)];
    [self button:@"Twin" at:NSMakePoint(200, 60)];
    [self button:@"Off" at:NSMakePoint(20, 20)].enabled = NO;
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    // The parent reads this line to learn which window to capture.
    printf("window %ld\n", (long)self.window.windowNumber);
    fflush(stdout);
}
@end

int main(void) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        Scratch *delegate = [Scratch new];
        app.delegate = delegate;
        // Never outlive a test that forgot to close it.
        [NSTimer scheduledTimerWithTimeInterval:60 repeats:NO block:^(NSTimer *t) { exit(0); }];
        [app run];
    }
    return 0;
}
